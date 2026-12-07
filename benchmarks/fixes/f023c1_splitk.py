"""Reconstruct the archived F023C first convolution on CPU and print JSON metrics."""

import argparse
import hashlib
import json
import math
import operator
import struct
from pathlib import Path


HIDDEN = 2048
ROWS = 8
TAPS = 2
GROUP_WIDTH = 16
GROUPS = HIDDEN // GROUP_WIDTH
STAGE_SIZE = ROWS * HIDDEN
TRACE_MARKER = b"F023C_ORACLE_JSON="
DRAFT_TENSORS = {
    "layers.0.attention_conv.kernel_projection.weight": (2 * TAPS * GROUPS, HIDDEN),
    "layers.0.attention_conv.base_kernel": (2, TAPS, HIDDEN),
    "layers.0.self_attn.q_proj.weight": (HIDDEN, HIDDEN),
}
F32 = struct.Struct("<f")
U32 = struct.Struct("<I")


def f32(value):
    return F32.unpack(F32.pack(value))[0]


def decode_bf16(bits):
    return F32.unpack(U32.pack(bits << 16))[0]


def round_bf16(value):
    bits = U32.unpack(F32.pack(value))[0]
    return decode_bf16((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16)


def read_draft_tensors(path):
    pack_size = path.stat().st_size
    with path.open("rb") as pack:
        header = pack.read(64)
        if len(header) != 64 or header[:8] != b"BASALTMF":
            raise ValueError("invalid Basalt header")
        version, count = struct.unpack_from("<II", header, 8)
        if version != 2 or count > (65536 - 64) // 128:
            raise ValueError("unsupported Basalt section table")

        sections = []
        for _ in range(count):
            entry = pack.read(128)
            if len(entry) != 128:
                raise ValueError("truncated Basalt section table")
            if entry[:64].split(b"\0", 1)[0] == b"dflash2":
                offset, length = struct.unpack_from("<QQ", entry, 64)
                sections.append((offset, length, entry[80:112].hex()))
        if len(sections) != 1:
            raise ValueError("expected one dflash2 section")
        offset, length, declared_sha = sections[0]
        if length < 8 or offset + length > pack_size:
            raise ValueError("invalid dflash2 section bounds")

        pack.seek(offset)
        header_size = struct.unpack("<Q", pack.read(8))[0]
        if header_size > min(length - 8, 100_000_000):
            raise ValueError("invalid dflash2 Safetensors header")
        tensors = json.loads(pack.read(header_size))
        data_start = offset + 8 + header_size
        data_size = length - 8 - header_size
        weights = []
        for name, shape in DRAFT_TENSORS.items():
            tensor = tensors[name]
            if tensor["dtype"] != "BF16" or tuple(tensor["shape"]) != shape:
                raise ValueError(f"unexpected dtype or shape for {name}")
            start, end = tensor["data_offsets"]
            if start < 0 or end > data_size or end - start != 2 * math.prod(shape):
                raise ValueError(f"invalid data offsets for {name}")
            pack.seek(data_start + start)
            weights.append(tuple(decode_bf16(word[0]) for word in struct.iter_unpack("<H", pack.read(end - start))))
    return weights, {"section_offset": offset, "section_bytes": length, "declared_section_sha256": declared_sha}


def load_stages(raw):
    _, marker, payload = raw.partition(TRACE_MARKER)
    if not marker:
        raise ValueError("missing F023C_ORACLE_JSON marker")
    record, _ = json.JSONDecoder().raw_decode(payload.decode())
    trace = record["first_layer_stages"]
    if len(trace) != 8 * STAGE_SIZE:
        raise ValueError("unexpected first_layer_stages shape")
    return [tuple(map(decode_bf16, trace[start : start + STAGE_SIZE])) for start in range(0, 3 * STAGE_SIZE, STAGE_SIZE)]


def project(inputs, weights, split_k):
    input_rows = [inputs[i : i + HIDDEN] for i in range(0, len(inputs), HIDDEN)]
    weight_rows = [weights[i : i + HIDDEN] for i in range(0, len(weights), HIDDEN)]
    spans = [(i, i + split_k) for i in range(0, HIDDEN, split_k)]
    result = []
    for row in input_rows:
        for weight in weight_rows:
            partials = [round_bf16(math.fsum(map(operator.mul, row[start:end], weight[start:end]))) for start, end in spans]
            result.append(round_bf16(math.fsum(partials)))
    return result


def convolve(inputs, delta, base_kernel, fuse_second_tap):
    result = []
    for row in range(ROWS):
        for channel in range(HIDDEN):
            group = channel // GROUP_WIDTH
            offset = row * 2 * TAPS * GROUPS + group
            i = row * HIDDEN + channel
            coefficient = f32(base_kernel[channel] + delta[offset])
            value = f32(coefficient * inputs[i] + 0.0)
            if row:
                coefficient = f32(base_kernel[HIDDEN + channel] + delta[offset + GROUPS])
                previous = coefficient * inputs[i - HIDDEN]
                if not fuse_second_tap:
                    previous = f32(previous)
                value = f32(value + previous)
            result.append(round_bf16(value))
    return result


def compare(values, reference):
    errors = [value - expected for value, expected in zip(values, reference, strict=True)]
    different = [F32.pack(value) != F32.pack(expected) for value, expected in zip(values, reference, strict=True)]
    return {
        "elements": len(values),
        "different": sum(different),
        "different_per_row": [sum(different[i : i + HIDDEN]) for i in range(0, len(values), HIDDEN)],
        "max_abs": max(map(abs, errors)),
        "relative_l2": math.sqrt(math.fsum(x * x for x in errors) / math.fsum(y * y for y in reference)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path, help="Basalt pack containing the original BF16 dflash2 Safetensors section")
    parser.add_argument("trace", type=Path, help="F023C log containing F023C_ORACLE_JSON and its first_layer_stages")
    args = parser.parse_args()

    trace_bytes = args.trace.read_bytes()
    norm, conv_observed, query_observed = load_stages(trace_bytes)
    (delta_weight, base_kernel, query_weight), provenance = read_draft_tensors(args.pack)
    convolution = {}
    delta_group_99 = {}
    for split_k in (2048, 1024, 512, 256, 128):
        delta = project(norm, delta_weight, split_k)
        convolution[split_k] = {
            "fused_second_tap": compare(convolve(norm, delta, base_kernel, True), conv_observed),
            "separate_second_tap": compare(convolve(norm, delta, base_kernel, False), conv_observed),
        }
        delta_group_99[split_k] = delta[99]
    query = {
        split_k: compare(project(conv_observed, query_weight, split_k), query_observed)
        for split_k in (2048, 256)
    }
    print(json.dumps({
        "method": "High-precision dot per chunk, BF16 chunk rounding, widened sum, BF16 result",
        "source": {**provenance, "trace_sha256": hashlib.sha256(trace_bytes).hexdigest()},
        "convolution": convolution,
        "delta_row_0_group_99": delta_group_99,
        "query_given_observed_convolution": query,
    }, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
