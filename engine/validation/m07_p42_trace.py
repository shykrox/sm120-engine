"""Compare forced p42 traces and replay differing projection rows from NVIDIA weights."""

import argparse
from bisect import bisect_left
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compiler"))
from m06_modelopt import Source, model_shapes, source_pin


FP4 = (0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.)
FIELDS = {"input_f32": 4, "activation_e2m1": .5, "activation_ue4m3": 1 / 16, "output_bf16": 2}
SCALES = ("input_scale_f32", "weight_scale_f32", "alpha_f32")


def load_trace(path, shapes, ids):
    trace = {}
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            record = json.loads(line)
            pos, name = record["position"], record["name"]
            n, k = shapes[name]
            if (not 0 <= pos < len(ids) or record["token"] != ids[pos] or (pos, name) in trace or
                    (n, k) != (record["n"], record["k"])):
                raise ValueError(f"Unexpected projection identity in {path}: {pos}, {name}")
            for field, elements in FIELDS.items():
                raw = bytes.fromhex(record[field])
                if len(raw) != (n if field == "output_bf16" else k) * elements:
                    raise ValueError(f"Invalid byte count for {field} in {path}: {pos}, {name}")
                record[field] = raw
            trace[pos, name] = record
    if len(trace) != len(ids) * len(shapes):
        raise ValueError(f"Incomplete projection trace: {path}")
    return trace, digest.hexdigest()


def f32(raw):
    return struct.unpack("<f", raw)[0]


def round_f32(value):
    return f32(struct.pack("<f", value))


def bf16(raw):
    return f32(b"\0\0" + raw)


def round_bf16(value):
    bits, = struct.unpack("<I", struct.pack("<f", value))
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
    return bf16(rounded.to_bytes(2, "little"))


def ue4m3(value):
    if value >= 127:
        raise ValueError("Invalid E4M3 scale code")
    exponent, mantissa = divmod(value, 8)
    return math.ldexp(mantissa, -9) if exponent == 0 else math.ldexp(8 + mantissa, exponent - 10)


UE4M3 = tuple(map(ue4m3, range(127)))
FP4_MIDPOINTS = tuple((low + high) / 2 for low, high in zip(FP4[:7], FP4[1:8]))


def requantize(record):
    decode_scale = f32(bytes.fromhex(record["input_scale_f32"]))
    scaled = [round_f32(round_bf16(x) / decode_scale) for x, in struct.iter_unpack("<f", record["input_f32"])]
    payload, scales = bytearray(), bytearray()
    for start in range(0, len(scaled), 16):
        group = scaled[start:start + 16]
        exact_scale = round_f32(max(map(abs, group)) / 6)
        high = min(bisect_left(UE4M3, exact_scale), len(UE4M3) - 1)
        low = max(0, high - 1)
        code = min((low, high), key=lambda index: (abs(exact_scale - UE4M3[index]), index % 2))
        scales.append(code)
        inverse = round_f32(1 / UE4M3[code]) if code else 0.
        values = []
        for value in group:
            normalized = round_f32(value * inverse)
            magnitude = abs(normalized)
            code = bisect_left(FP4_MIDPOINTS, magnitude)
            if code % 2 and code < len(FP4_MIDPOINTS) and magnitude == FP4_MIDPOINTS[code]:
                code += 1
            values.append(code | (8 if math.copysign(1., normalized) < 0 else 0))
        payload.extend(low | (high << 4) for low, high in zip(values[::2], values[1::2]))
    return {"activation_e2m1": payload, "activation_ue4m3": scales}


def decode_fp4(payload, scales):
    decoded_scales = [ue4m3(scale) for scale in scales]
    return [FP4[code] * decoded_scales[index // 8] for index, pair in enumerate(payload)
            for code in (pair & 15, pair >> 4)]


def replay_rows(source, candidate, reference, row_indices):
    name = candidate["name"]
    rows, width = candidate["n"], candidate["k"]
    input_scale = source.read(name.removesuffix("weight") + "input_scale", "F32", ())
    weight_scale = source.read(name + "_scale_2", "F32", ())
    alpha = struct.pack("<f", f32(input_scale) * f32(weight_scale))
    for record in (candidate, reference):
        if [bytes.fromhex(record[field]) for field in SCALES] != [input_scale, weight_scale, alpha]:
            raise ValueError(f"Projection scales differ from NVIDIA source for {name}")
    activation = decode_fp4(candidate["activation_e2m1"], candidate["activation_ue4m3"])
    results = []
    for row in row_indices:
        weight_codes = source.read(name, "U8", (rows, width // 2), row, 1)
        weight_scales = source.read(name + "_scale", "F8_E4M3", (rows, width // 16), row, 1)
        weights = decode_fp4(weight_codes, weight_scales)
        # All E2M1/UE4M3 products are dyadic and exactly representable in binary64.
        accumulator = math.fsum(x * w for x, w in zip(activation, weights))
        ideal_f32 = round_f32(accumulator)
        scaled = round_f32(accumulator * f32(alpha))
        witness = {
            "row": row, "weight_e2m1_sha256": hashlib.sha256(weight_codes).hexdigest(),
            "weight_ue4m3_sha256": hashlib.sha256(weight_scales).hexdigest(),
            "alpha_f32": f32(alpha), "exact_accumulator_f64": accumulator,
            "exact_scaled_f32": scaled, "exact_output_bf16": round_bf16(scaled),
            "rounded_accumulator_f32": ideal_f32,
            "rounded_accumulator_output_bf16": round_bf16(ideal_f32 * f32(alpha)),
            "candidate_output_bf16": bf16(candidate["output_bf16"][2 * row:2 * row + 2]),
            "reference_output_bf16": bf16(reference["output_bf16"][2 * row:2 * row + 2]),
        }
        if "unit_alpha_output_f32" in candidate:
            raw = bytes.fromhex(candidate["unit_alpha_output_f32"])
            measured = f32(raw[4 * row:4 * row + 4])
            witness["probe_accumulator_f32"] = measured
            witness["probe_output_bf16"] = round_bf16(measured * f32(alpha))
        results.append(witness)
    return results


def first_differences(source, native, reference):
    per_position = {}
    for key, candidate in native.items():
        position, name = key
        record = per_position.setdefault(position, {})
        expected = reference[key]
        if any(candidate[scale] != expected[scale] for scale in SCALES):
            raise ValueError(f"Mismatched recipe at {key}")
        for field in ("activation_e2m1", "activation_ue4m3"):
            a, b = candidate[field], expected[field]
            if a != b and field not in record:
                indices = [index for index, pair in enumerate(zip(a, b)) if pair[0] != pair[1]]
                native_replay, oracle_replay = requantize(candidate)[field], requantize(expected)[field]
                record[field] = {"name": name, "different_bytes": len(indices),
                                 "native_repack_differs_bytes": sum(x != y for x, y in zip(native_replay, a)),
                                 "reference_repack_differs_bytes": sum(x != y for x, y in zip(oracle_replay, b)),
                                 "first_offsets_and_bytes": [[i, a[i], b[i]] for i in indices[:4]]}
        if "same_operands_output" not in record and all(candidate[f] == expected[f]
                for f in ("activation_e2m1", "activation_ue4m3")):
            a, b = candidate["output_bf16"], expected["output_bf16"]
            if a != b:
                rows = [index // 2 for index in range(0, len(a), 2) if a[index:index + 2] != b[index:index + 2]]
                profile = {field: candidate[field] for field in ("algorithm_id", "split_k", "reduction_scheme",
                           "same_algo_fp32_check", "alternate_fp32_heuristic", "alternate_fp32_found", "fp32_run")
                           if field in candidate}
                record["same_operands_output"] = {"name": name, "different_rows": len(rows), **profile,
                    "rows": replay_rows(source, candidate, expected, rows[:4])}
    return per_position


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--ids", required=True, type=lambda s: [int(value) for value in s.split(",")])
    args = parser.parse_args()
    source = Source(args.source, source_pin())
    config = json.loads((args.source / "config.json").read_text())
    shapes, _, _ = model_shapes(config)
    native, native_hash = load_trace(args.native, shapes, args.ids)
    reference, reference_hash = load_trace(args.reference, shapes, args.ids)
    print(json.dumps({"input_ids": args.ids, "source_revision": source_pin()["revision"],
                      "native_trace_sha256": native_hash, "reference_trace_sha256": reference_hash,
                      "differences": first_differences(source, native, reference)}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
