"""Compare pinned Qwen3 NVFP4 checkpoint slices with local BF16 and sm120-p41."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from urllib.error import URLError
from urllib.request import Request, urlopen

from packed_manifest import HEADER, ROOT, shapes

SOURCES = ROOT / "reports/mission-05/quant-sources.json"
BF16_SOURCE = ROOT / "reports/mission-03/qwen-source.json"
CHECKPOINTS = ROOT / "engine/checkpoints"
FIRST_ROW, ROW_COUNT = 124, 8
MAX_READ = 512 * 1024
DTYPE_BYTES = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1}
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
PROJECTIONS = (
    (0, "self_attn.q_proj", "input_layernorm"),
    (0, "self_attn.o_proj", None),
    (18, "mlp.gate_proj", "post_attention_layernorm"),
    (35, "self_attn.v_proj", "input_layernorm"),
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_http_range(open_url, url, start, count, size, etag):
    if not (0 <= start < start + count <= size and count <= MAX_READ):
        raise ValueError("Invalid or oversized shard range")
    end = start + count - 1
    request = Request(url, headers={"Range": f"bytes={start}-{end}"})
    with open_url(request, timeout=20) as response:
        if (response.status != 206 or response.headers.get("ETag") != etag or
                response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"):
            raise ValueError("Unexpected HTTP status, ETag, or range for pinned shard")
        result = response.read(count + 1)
    if len(result) != count:
        raise ValueError("Unexpected shard response length")
    return result


def read_local(path, start, count):
    with path.open("rb") as stream:
        stream.seek(start)
        result = stream.read(count)
    if len(result) != count:
        raise ValueError(f"Truncated read in {path.name}")
    return result


class SafeTensor:
    def __init__(self, read, size):
        self.read = read
        length, = struct.unpack("<Q", read(0, 8))
        if not 0 < length <= min(MAX_READ, size - 8):
            raise ValueError("Unexpected Safetensors header length")
        self.data_start = length + 8
        self.data_size = size - self.data_start
        self.header = json.loads(read(8, length))

    def slice(self, key, dtype, shape, first, count):
        entry = self.header[key]
        rows = shape[0] if shape else 1
        row_size = DTYPE_BYTES[dtype] * math.prod(shape[1:])
        start, end = entry["data_offsets"]
        if (entry["dtype"] != dtype or tuple(entry["shape"]) != shape or
                not 0 <= start <= end <= self.data_size or end - start != rows * row_size or
                not 0 <= first < first + count <= rows):
            raise ValueError(f"Unexpected dtype, shape or offsets for {key}")
        return self.read(self.data_start + start + first * row_size, count * row_size)


class Checkpoint:
    def __init__(self, files, read_small, open_shard):
        self.files = files
        self.open_shard = open_shard
        self.weight_map = json.loads(read_small("model.safetensors.index.json"))["weight_map"]
        self.config = json.loads(read_small("config.json"))
        self.shards = {}
        self.samples = {}

    def sample(self, key, dtype, shape, first=0, count=1):
        shard = self.weight_map[key]
        if shard not in self.shards:
            self.shards[shard] = self.open_shard(shard, self.files[shard])
        data = self.shards[shard].slice(key, dtype, shape, first, count)
        self.samples[key] = {"sha256": sha256(data), "bytes": len(data), "dtype": dtype,
                             "shape": shape, "first": first, "count": count}
        return data


def remote_checkpoint(pin):
    url = f'https://huggingface.co/{pin["repo"]}/resolve/{pin["revision"]}/'
    files = pin["files"]

    def read_small(name):
        info = files[name]
        with urlopen(url + name, timeout=20) as response:
            data = response.read(info["size"] + 1)
        if len(data) != info["size"] or sha256(data) != info["sha256"]:
            raise ValueError(f"Pinned metadata hash mismatch: {name}")
        return data

    def open_shard(name, info):
        def read(start, count):
            return read_http_range(urlopen, url + name, start, count, info["size"],
                                   f'"{info["xet"]}"')
        return SafeTensor(read, info["size"])

    return Checkpoint(files, read_small, open_shard)


def local_checkpoint(directory, pin):
    files = {item["path"]: item for item in pin["files"]}

    def read_small(name):
        data = read_local(directory / name, 0, files[name]["size"])
        prefix = f"blob {len(data)}\0".encode()
        if hashlib.sha1(prefix + data).hexdigest() != files[name]["oid"]:
            raise ValueError(f"Official metadata hash mismatch: {name}")
        return data

    def open_shard(name, info):
        path = directory / name
        if path.stat().st_size != info["size"]:
            raise ValueError(f"Official shard size mismatch: {name}")
        return SafeTensor(lambda start, count: read_local(path, start, count), info["size"])

    return Checkpoint(files, read_small, open_shard)


def bf16(raw):
    return [struct.unpack("<f", b"\x00\x00" + raw[i:i + 2])[0]
            for i in range(0, len(raw), 2)]


def e4m3(code):
    if code >= 127:
        raise ValueError("Invalid nonnegative finite E4M3 scale")
    exponent, mantissa = divmod(code, 8)
    return math.ldexp(1.0 + mantissa / 8, exponent - 7) if exponent else mantissa / 512


def decode_nvfp4(packed, scales, divisor):
    if len(packed) != len(scales) * 8 or not math.isfinite(divisor) or divisor <= 0:
        raise ValueError("Invalid NVFP4 payload or tensor divisor")
    result = []
    for group, code in enumerate(scales):
        factor = e4m3(code) / divisor
        for byte in packed[group * 8:(group + 1) * 8]:
            for nibble in (byte & 15, byte >> 4):
                result.append(E2M1[nibble & 7] * (-factor if nibble & 8 else factor))
    return result


def norm_ratio(original, smoothed):
    if len(original) != len(smoothed) or any(not math.isfinite(x) or x == 0
                                              for x in (*original, *smoothed)):
        raise ValueError("Cannot infer SmoothQuant ratio from norm weights")
    return [old / new for old, new in zip(original, smoothed)]


def p41_scale_offset(row, group, width):
    tile = (row // 128) * (width // 64) + group // 4
    return tile * 512 + (row % 32) * 16 + (row % 128 // 32) * 4 + group % 4


def p41_slice(directory, key, rows, width):
    path = directory / f"{key}.p4"
    raw_header = read_local(path, 0, HEADER.size)
    magic, n, k, scale = HEADER.unpack(raw_header)
    if (magic, n, k) != (b"SM120P41", rows, width) or not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid p41 header: {key}")
    payload = read_local(path, HEADER.size + FIRST_ROW * width // 2, ROW_COUNT * width // 2)
    tile_row_bytes = (width // 64) * 512
    base = FIRST_ROW // 128 * tile_row_bytes
    last_tile_end = ((FIRST_ROW + ROW_COUNT - 1) // 128 + 1) * tile_row_bytes
    scale_tiles = read_local(path, HEADER.size + rows * width // 2 + base, last_tile_end - base)
    scales = bytes(scale_tiles[p41_scale_offset(row, group, width) - base]
                   for row in range(FIRST_ROW, FIRST_ROW + ROW_COUNT)
                   for group in range(width // 16))
    evidence = {"payload_sha256": sha256(payload), "logical_scale_sha256": sha256(scales),
                "weight_scale_multiplier": scale}
    return decode_nvfp4(payload, scales, 1.0 / scale), evidence


def error_metrics(reference, candidate):
    error = [x - y for x, y in zip(reference, candidate, strict=True)]
    ref_norm2 = math.fsum(x * x for x in reference)
    cand_norm2 = math.fsum(x * x for x in candidate)
    return {"relative_l2": math.sqrt(math.fsum(x * x for x in error) / ref_norm2),
            "max_abs": max(map(abs, error)),
            "cosine": math.fsum(x * y for x, y in zip(reference, candidate)) /
                      math.sqrt(ref_norm2 * cand_norm2)}


def external_slice(label, external, module, rows, width):
    if label == "nvidia":
        names = ("weight", "weight_scale_2", "input_scale")
        scalar_shape = ()
    else:
        names = ("weight_packed", "weight_global_scale", "input_global_scale")
        scalar_shape = (1,)
    payload = external.sample(f"{module}.{names[0]}", "U8", (rows, width // 2),
                              FIRST_ROW, ROW_COUNT)
    scales = external.sample(f"{module}.weight_scale", "F8_E4M3", (rows, width // 16),
                             FIRST_ROW, ROW_COUNT)
    weight, = struct.unpack("<f", external.sample(f"{module}.{names[1]}", "F32", scalar_shape))
    activation, = struct.unpack("<f", external.sample(f"{module}.{names[2]}", "F32", scalar_shape))
    if any(not math.isfinite(value) or value <= 0 for value in (weight, activation)):
        raise ValueError(f"Invalid weight or activation scale: {module}")
    multiplier = label == "nvidia"
    divisor = 1.0 / weight if multiplier else weight
    evidence = {"weight_scale_stored": weight, "activation_scale_stored": activation,
                "scalars_are_multipliers": multiplier, "weight_dequant_multiplier": 1.0 / divisor}
    return decode_nvfp4(payload, scales, divisor), evidence


def run(reference_path, packed_path):
    pins = json.loads(SOURCES.read_text())
    official = json.loads(BF16_SOURCE.read_text())
    reference = local_checkpoint(reference_path, official)
    checkpoints = {label: remote_checkpoint(pins[label]) for label in ("redhat", "nvidia")}
    method = {name: cp.config["quantization_config"]["quant_method"] for name, cp in checkpoints.items()}
    if method != {"redhat": "compressed-tensors", "nvidia": "modelopt"}:
        raise ValueError("Unexpected external quantization dialect")
    expected_shapes = {key: (rows, width) for key, rows, width in shapes(reference.config)}
    metrics = {}
    for layer, projection, norm in PROJECTIONS:
        prefix = f"model.layers.{layer}"
        module = f"{prefix}.{projection}"
        tensor = f"{module}.weight"
        rows, width = expected_shapes[tensor]
        w_ref = bf16(reference.sample(tensor, "BF16", (rows, width), FIRST_ROW, ROW_COUNT))
        packed, evidence = p41_slice(packed_path, tensor, rows, width)
        metrics[tensor] = {"shape": [rows, width], "local_p41": evidence | error_metrics(w_ref, packed)}
        for label, external in checkpoints.items():
            w_external, evidence = external_slice(label, external, module, rows, width)
            direct = error_metrics(w_ref, w_external)
            evidence["direct_comparison"] = direct
            if norm:
                key = f"{prefix}.{norm}.weight"
                original_norm = bf16(reference.sample(key, "BF16", (width,), 0, width))
                external_norm = bf16(external.sample(key, "BF16", (width,), 0, width))
                ratio = norm_ratio(original_norm, external_norm)
                unfused = [value / ratio[i % width] for i, value in enumerate(w_external)]
                evidence["norm_scale_ratio"] = {"min": min(ratio), "max": max(ratio),
                                                "channels_changed": sum(x != 1 for x in ratio)}
                evidence["norm_adjusted_comparison"] = error_metrics(w_ref, unfused)
            metrics[tensor][label] = evidence
    head = "lm_head.weight"
    head_shape = expected_shapes[head]
    ref_head = reference.sample(head, "BF16", head_shape, FIRST_ROW, ROW_COUNT)
    return {"reference_revision": official["revision"], "sample_rows": [FIRST_ROW, FIRST_ROW + ROW_COUNT],
            "checkpoints": {label: {"revision": pins[label]["revision"], "quant_method": method[label],
                                    "head_slice_matches_reference": cp.sample(
                                        head, "BF16", head_shape, FIRST_ROW, ROW_COUNT) == ref_head,
                                    "samples": cp.samples} for label, cp in checkpoints.items()},
            "metrics": metrics, "reference_samples": reference.samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=CHECKPOINTS / "Qwen3-8B")
    parser.add_argument("--packed", type=Path, default=CHECKPOINTS / "Qwen3-8B-sm120p41")
    args = parser.parse_args()
    try:
        result = run(args.reference, args.packed)
    except URLError as error:
        sys.exit(f"Pinned Hugging Face request failed ({getattr(error, 'code', type(error).__name__)})")
    except (OSError, ValueError, KeyError, struct.error) as error:
        sys.exit(f"NVFP4 comparison failed: {error}")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
