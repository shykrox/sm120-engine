"""Compare the C++ MoE probe with a direct read of selected NInfer v3 planes."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile


def align(value, multiple):
    return -(-value // multiple) * multiple


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def bf16(value):
    word, = struct.unpack("<I", struct.pack("<f", value))
    rounded = word + 0x7fff + ((word >> 16) & 1)
    return struct.unpack("<f", struct.pack("<I", rounded & 0xffff0000))[0]


def sigmoid(value):
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    return math.exp(value) / (1 + math.exp(value))


def silu_product(gate, up):
    exponential = f32(math.exp(-abs(gate)))
    probability = f32((1 if gate >= 0 else exponential) / f32(1 + exponential))
    return bf16(f32(gate * probability) * up)


class Pack:
    def __init__(self, path, stack):
        entry = stack.enter_context(path.open("rb"))
        magic, metadata_size, artifact_id = struct.unpack("<8sQ16s", entry.read(32))
        if magic != b"NINFER\0\3" or not 0 < metadata_size <= 100_000_000:
            raise ValueError("invalid NInfer v3 entry")
        metadata = entry.read(metadata_size)
        directory = json.loads(metadata)
        self.metadata_sha256 = hashlib.sha256(metadata).hexdigest()
        self.config = directory["components"]["text"]["config"]
        self.bindings = directory["bindings"]
        self.objects = {item["id"]: item for item in directory["objects"]}
        self.parts = []
        for index, record in enumerate(directory["files"]):
            payload_bytes = record["payload_bytes"]
            if index == 0:
                file, base = entry, align(32 + metadata_size, 4096)
            else:
                name = record["path"]
                if Path(name).name != name or name in {".", ".."}:
                    raise ValueError("invalid continuation path")
                file = stack.enter_context(path.with_name(name).open("rb"))
                frame = struct.unpack("<8sQ16s", file.read(32))
                if frame != (b"NINPRT\0\3", index, artifact_id):
                    raise ValueError("invalid continuation header")
                base = 4096
            if base + payload_bytes != os.fstat(file.fileno()).st_size:
                raise ValueError("invalid continuation length")
            self.parts.append((file.fileno(), base, payload_bytes))
        self.bytes_read = 0
        self.nvfp4_bytes_read = 0
        self.nvfp4_raw = hashlib.sha256()

    def take(self, obj, relative, size):
        if not 0 <= relative <= obj["bytes"] - size:
            raise ValueError("invalid NInfer plane range")
        offset = obj["offset"] + relative
        remain = size
        chunks = []
        for fd, base, part_size in self.parts:
            if offset >= part_size:
                offset -= part_size
                continue
            requested = min(part_size - offset, remain)
            chunk = os.pread(fd, requested, base + offset)
            if len(chunk) != requested:
                raise ValueError("short NInfer plane read")
            chunks.append(chunk)
            remain -= requested
            if not remain:
                break
            offset = 0
        if remain:
            raise ValueError("NInfer plane outside logical payload")
        payload = b"".join(chunks)
        self.bytes_read += size
        if obj["format"] == "nvfp4":
            self.nvfp4_bytes_read += size
            self.nvfp4_raw.update(payload)
        return payload

    def matrix(self, key):
        binding = self.bindings[key]
        if "parts" in binding:
            part, = binding["parts"]
            obj = self.objects[part["object"]]
            start, end = part["range"]
            columns = obj["shape"][1]
            if start % columns or end % columns:
                raise ValueError("unaligned matrix binding")
            return obj, start // columns, (end - start) // columns
        obj = self.objects[binding["object"]]
        return obj, 0, obj["shape"][0]

    def project(self, key, inputs):
        obj, begin, rows = self.matrix(key)
        parent_rows, columns = obj["shape"]
        if columns != len(inputs):
            raise ValueError("inconsistent projection dimensions")
        if obj["format"] == "bf16":
            raw = self.take(obj, 2 * begin * columns, 2 * rows * columns)
            return self.router_projection(raw, columns, inputs)
        if obj["format"] == "q8_g32_fp16":
            width = align(columns, 128)
            scales_base = align(parent_rows * width, 256)
            scales_stride = width // 16
            raw = self.take(obj, begin * width, rows * width)
            scales = self.take(obj, scales_base + begin * scales_stride, rows * scales_stride)
            return self.q8_projection(raw, scales, width, inputs)
        if obj["format"] == "nvfp4":
            scale_base = align(parent_rows * columns // 2, 256)
            divisor_base = scale_base + parent_rows * columns // 16
            rows_per_divisor = parent_rows // obj.get("divisors", 1)
            divisor, = struct.unpack("<f", self.take(obj, divisor_base + 4 * (begin // rows_per_divisor), 4))
            raw = self.take(obj, begin * columns // 2, rows * columns // 2)
            swizzled = self.take(obj, scale_base + begin * columns // 16, rows * columns // 16)
            return self.nvfp4_projection(raw, swizzled, divisor, inputs)
        raise ValueError(f"unknown format {obj['format']}")

    @staticmethod
    def router_projection(raw, columns, inputs):
        scores = []
        for start in range(0, len(raw), columns * 2):
            words = struct.unpack_from(f"<{columns}H", raw, start)
            row = struct.unpack(f"<{columns}f", struct.pack(f"<{columns}I", *(word << 16 for word in words)))
            scores.append(f32(math.fsum(weight * value for weight, value in zip(row, inputs))))
        return scores

    @staticmethod
    def q8_projection(raw, scales, width, inputs):
        signed = memoryview(raw).cast("b")
        scale_words = tuple(value for value, in struct.iter_unpack("<e", scales))
        results = []
        for start in range(0, len(raw), width):
            result = math.fsum(code * scale_words[start // 32 + col // 32] * value
                               for col, (code, value) in enumerate(zip(signed[start:start + width], inputs)))
            results.append(bf16(result))
        return results

    @staticmethod
    def nvfp4_projection(raw, swizzled, divisor, inputs):
        # Invert the swizzle in storage order, with row lanes as the innermost 32 groups of four.
        columns = len(inputs)
        groups = columns // 16
        rows = len(raw) * 2 // columns
        natural = bytearray(rows * groups)
        for base in range(0, len(swizzled), 512):
            tile, quad = divmod(base // 512, columns // 64)
            for lane in range(32):
                for warp in range(4):
                    source = base + lane * 16 + warp * 4
                    target = (128 * tile + 32 * warp + lane) * groups + quad * 4
                    natural[target:target + 4] = swizzled[source:source + 4]
        decoded_scales = tuple(
            (code & 7) / 512 if code < 8 else math.ldexp(1 + (code & 7) / 8, (code >> 3) - 7)
            for code in range(127)
        )
        magnitudes = (0, .5, 1, 1.5, 2, 3, 4, 6)
        codes = magnitudes + tuple(-value for value in magnitudes)
        low = tuple(codes[byte % 16] for byte in range(256))
        high = tuple(codes[byte // 16] for byte in range(256))
        x_pairs = tuple(zip(inputs[::2], inputs[1::2]))
        output = []
        for row in range(rows):
            row_scales = natural[row * groups:(row + 1) * groups]
            start = row * columns // 2
            dot = math.fsum(
                (low[byte] * even + high[byte] * odd) * decoded_scales[row_scales[pair // 8]]
                for pair, (byte, (even, odd)) in enumerate(zip(raw[start:start + columns // 2], x_pairs))
            )
            output.append(bf16(dot / divisor))
        return output


def reference(pack, layer, inputs):
    x = [bf16(value) for value in inputs]
    root = f"text/layers/{layer}/moe"
    logits = pack.project(f"{root}/router", x)
    shared_logit, = pack.project(f"{root}/shared_score", x)
    ids = sorted(range(len(logits)), key=lambda index: (-logits[index], index))
    ids = ids[:pack.config["num_experts_per_tok"]]
    exponentials = [math.exp(logits[index] - logits[ids[0]]) for index in ids]
    weights = [value / math.fsum(exponentials) for value in exponentials]

    def ffn(prefix):
        gate = pack.project(f"{prefix}/gate", x)
        up = pack.project(f"{prefix}/up", x)
        product = [silu_product(g, u) for g, u in zip(gate, up)]
        return pack.project(f"{prefix}/down", product)

    outputs = [ffn(f"{root}/experts/{index}") for index in ids]
    routed = [math.fsum(w * value for w, value in zip(weights, column)) for column in zip(*outputs)]
    shared = ffn(f"{root}/shared")
    shared_weight = sigmoid(shared_logit)
    result = [bf16(value + shared_weight * unit) for value, unit in zip(routed, shared)]
    return dict(logits=logits, expert_ids=ids, expert_weights=weights, shared_logit=shared_logit,
                shared_weight=shared_weight, routed=routed, shared=shared, output=result,
                packed_bytes_read=pack.bytes_read, routed_nvfp4_bytes_read=pack.nvfp4_bytes_read)


def run_probe(probe, path, layer, inputs, temp):
    state = temp / "input.txt"
    state.write_text(" ".join(str(value) for value in inputs))
    return subprocess.run([probe, path, str(layer), state], capture_output=True, text=True, check=False)


def compare(probe, path, layer, inputs, temp):
    result = run_probe(probe, path, layer, inputs, temp)
    if result.returncode:
        raise RuntimeError(result.stderr)
    actual = json.loads(result.stdout)
    with ExitStack() as stack:
        pack = Pack(path, stack)
        expected = reference(pack, layer, inputs)
        report = {
            "metadata_sha256": pack.metadata_sha256,
            "input_fp32_sha256": hashlib.sha256(struct.pack(f"<{len(inputs)}f", *inputs)).hexdigest(),
            "routed_nvfp4_raw_sha256": pack.nvfp4_raw.hexdigest(),
        }

    for key in ("expert_ids", "packed_bytes_read", "routed_nvfp4_bytes_read"):
        if actual[key] != expected[key]:
            raise AssertionError(f"{key}: {actual[key]} != {expected[key]}")
        report[key] = actual[key]
    errors = {}
    for key in ("logits", "expert_weights", "shared_logit", "shared_weight", "routed", "shared", "output"):
        lhs, rhs = actual[key], expected[key]
        if not isinstance(lhs, list):
            lhs, rhs = [lhs], [rhs]
        differences = [abs(f32(a) - b) for a, b in zip(lhs, rhs)]
        if len(lhs) != len(rhs) or any(error > 2e-6 * max(1, abs(value))
                                      for error, value in zip(differences, rhs)):
            raise AssertionError(f"{key}: max absolute error {max(differences)}")
        errors[key] = max(differences)
    report["max_abs_error"] = errors
    report["output_sha256"] = hashlib.sha256(struct.pack(f"<{len(actual['output'])}f", *actual["output"])).hexdigest()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--layer", type=int, default=0)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Space-separated FP32 values.")
    source.add_argument("--block-trace", type=Path, help="Block trace with an ffn_input for each token.")
    parser.add_argument("--positions", type=int, nargs="+", help="Positions to compare in the block trace.")
    args = parser.parse_args()
    with ExitStack() as stack:
        hidden = Pack(args.pack, stack).config["hidden_size"]
    if args.positions and not args.block_trace:
        parser.error("--positions requires --block-trace")
    if args.block_trace:
        trace = json.loads(args.block_trace.read_text())
        positions = args.positions or range(len(trace["token_ids"]))
        cases = {f"position_{i}_token_{trace['token_ids'][i]}": trace["tokens"][i]["ffn_input"] for i in positions}
    elif args.input:
        cases = {"provided": [float(x) for x in args.input.read_text().split()]}
    else:
        cases = {
            "basis_37": [float(index == 37) for index in range(hidden)],
            "dense": [((index * 31 + 17) % 97 - 48) / 127 for index in range(hidden)],
        }
    with tempfile.TemporaryDirectory(prefix="qwen4-experts-oracle-") as directory:
        results = {name: compare(args.probe, args.pack, args.layer, x, Path(directory))
                   for name, x in cases.items()}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
