"""Replay TP1 p42 operands through TP2 and locate differences on an imposed input."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

from m07_p42_trace import (Source, bf16, decode_fp4, f32, model_shapes, requantize, round_bf16,
                           round_f32, source_pin, ue4m3)
from m06_modelopt import HEADER, MAGIC, digest, swizzle_scales


ROOT = Path(__file__).resolve().parents[2]
OPERANDS = {"input_f32": (4, 1), "activation_e2m1": (1, 2), "activation_ue4m3": (1, 16)}
GLOBALS = ("input_scale_f32", "weight_scale_f32", "alpha_f32")
PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
               "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def split_k(name):
    return name.endswith((".o_proj.weight", ".down_proj.weight"))


def raw(record, field, size):
    value = bytes.fromhex(record[field])
    if len(value) != size:
        raise ValueError(f"{record['name']}: {field} has {len(value)} bytes, expected {size}")
    return value


def mono_records(path, config, position):
    evidence = json.loads((ROOT / "reports/mission-07/p42-witnesses.json").read_text())
    sha = digest(path)
    if sha not in (evidence["sha256"]["p42-up.jsonl"], evidence["sha256"]["p42-gate.jsonl"]):
        raise ValueError("TP1 capture does not match the M07 evidence")
    ids = evidence["input_ids"]
    if not 0 <= position < len(ids):
        raise ValueError("Position is outside the forced M07 history")
    shapes, _, _ = model_shapes(config)
    expected = [f"model.layers.{layer}.{projection}.weight"
                for layer in range(config["num_hidden_layers"]) for projection in PROJECTIONS]
    records = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["position"] != position:
                continue
            name, n, k = row["name"], row["n"], row["k"]
            if row["token"] != ids[position] or shapes[name] != (n, k) or name in records:
                raise ValueError(f"Unexpected TP1 projection identity: {name}")
            for field, (size, divisor) in OPERANDS.items():
                row[field] = raw(row, field, k * size // divisor)
            for field in GLOBALS:
                row[field] = raw(row, field, 4)
            row["output_bf16"] = raw(row, "output_bf16", n * 2)
            records[name] = row
    if set(expected) != records.keys():
        raise ValueError("Incomplete TP1 projection coverage")
    return ids, sha, {name: records[name] for name in expected}


def partition(data, rank, along_k):
    if not along_k:
        return data
    half = len(data) // 2
    return data[rank * half:(rank + 1) * half]


def prepare(records, directory):
    directory.mkdir(mode=0o700)
    files = {}
    for name, mono in records.items():
        column_shard = split_k(name)
        width = mono["k"] // 2 if column_shard else mono["k"]
        for rank in range(2):
            payload = partition(mono["activation_e2m1"], rank, column_shard)
            scales = partition(mono["activation_ue4m3"], rank, column_shard)
            data = payload + swizzle_scales(scales, 1, width)
            name_rank = f"{name}.{rank}"
            (directory / name_rank).write_bytes(data)
            files[name_rank] = hashlib.sha256(data).hexdigest()
    return files


def rank_records(path, records, position, token, *, replay=True):
    projections, residuals = {}, {}
    with path.open() as stream:
        for line in stream:
            if not line.startswith('{"kind":'):
                continue
            data = json.loads(line)
            name, rank = data["name"], data["rank"]
            key = name, rank
            n, k = records[name]["n"], records[name]["k"]
            column_shard = split_k(name)
            if data["position"] != position or data["token"] != token or rank not in (0, 1):
                raise ValueError(f"Unexpected TP2 projection identity: {key}")
            if data["kind"] == "residual":
                if key in residuals or not column_shard:
                    raise ValueError(f"Unexpected TP2 residual: {key}")
                residuals[key] = raw(data, "residual_after_f32", n * 4)
                continue
            if not column_shard:
                n //= 2
            else:
                k //= 2
            if data["kind"] != "projection" or key in projections or (n, k) != (data["n"], data["k"]):
                raise ValueError(f"Unexpected TP2 projection: {key}")
            for field, (size, divisor) in OPERANDS.items():
                data[field] = raw(data, field, k * size // divisor)
            for field in GLOBALS:
                data[field] = raw(data, field, 4)
                if replay and data[field] != records[name][field]:
                    raise ValueError(f"TP1 and TP2 {field} differ: {key}")
            output = "partial_f32" if column_shard else "output_bf16"
            for field in ((output, f"replay_{output}") if replay else (output,)):
                data[field] = raw(data, field, n * (4 if column_shard else 2))
            if column_shard:
                data["residual_before_f32"] = raw(data, "residual_before_f32", n * 4)
            projections[key] = data
    keys = {(name, rank) for name in records for rank in range(2)}
    if projections.keys() != keys or residuals.keys() != {key for key in keys if split_k(key[0])}:
        raise ValueError("Incomplete TP2 projection or residual coverage")
    return projections, residuals


def differences(candidate, baseline, width):
    return [i // width for i in range(0, len(baseline), width)
            if candidate[i:i + width] != baseline[i:i + width]]


def floats(raw_values):
    return [value for value, in struct.iter_unpack("<f", raw_values)]


def reduce_partials(ranks, field, alpha):
    partials = [floats(rank[field]) for rank in ranks]
    summed = [round_f32(x + y) for x, y in zip(*partials, strict=True)]
    return partials, [round_bf16(value * alpha) for value in summed]


def bf16_bytes(values):
    return b"".join(struct.pack("<f", value)[2:] for value in values)


def compare(records, projections, residuals):
    summary, first = {}, {}
    for name, mono in records.items():
        column_shard = split_k(name)
        ranks = [projections[name, rank] for rank in range(2)]
        counts = {}
        for field in OPERANDS:
            width = 4 if field == "input_f32" else 1
            offsets = [differences(data[field], partition(mono[field], rank, column_shard), width)
                       for rank, data in enumerate(ranks)]
            counts[field] = [len(indices) for indices in offsets]
            if any(offsets) and field not in first:
                first[field] = {"name": name, "indices_by_rank": [indices[:4] for indices in offsets]}
        if column_shard:
            alpha = f32(mono["alpha_f32"])
            partials, natural = reduce_partials(ranks, "partial_f32", alpha)
            replay_partials, forced = reduce_partials(ranks, "replay_partial_f32", alpha)
            for rank, data in enumerate(ranks):
                before = floats(data["residual_before_f32"])
                expected = struct.pack(f"<{len(natural)}f", *(x + y for x, y in zip(before, natural, strict=True)))
                if expected != residuals[name, rank]:
                    raise ValueError(f"FP32 sum, alpha, BF16 and residual do not reproduce the GPU at {name}, rank {rank}")
            natural, forced = bf16_bytes(natural), bf16_bytes(forced)
        else:
            natural = b"".join(rank["output_bf16"] for rank in ranks)
            forced = b"".join(rank["replay_output_bf16"] for rank in ranks)
        counts["partial_or_output_change_on_replay"] = matching_replay = [
            len(differences(rank["replay_partial_f32"], rank["partial_f32"], 4)) if column_shard else
            len(differences(rank["replay_output_bf16"], rank["output_bf16"], 2)) for rank in ranks]
        for rank in range(2):
            if matching_replay[rank] and not any(counts[field][rank]
                                                for field in ("activation_e2m1", "activation_ue4m3")):
                raise ValueError(f"Repeated GEMM on identical bytes differed at {name}, rank {rank}")
        for label, output in (("native_output_bf16", natural), ("same_operands_output_bf16", forced)):
            offsets = differences(output, mono["output_bf16"], 2)
            counts[label] = len(offsets)
            scope = f"{label}_{'split_k' if column_shard else 'split_n'}"
            for key in (label, scope):
                if offsets and key not in first:
                    first[key] = {"name": name, "different_rows": len(offsets), "rows": []}
                    for row in offsets[:4]:
                        value = {"row": row, "tp1_bf16": bf16(mono["output_bf16"][2 * row:2 * row + 2]),
                                 "tp2_bf16": bf16(output[2 * row:2 * row + 2])}
                        if column_shard:
                            chosen = partials if label.startswith("native") else replay_partials
                            value["rank_accumulators_f32"] = [local[row] for local in chosen]
                            value["rank_sum_f32"] = round_f32(sum(value["rank_accumulators_f32"]))
                        first[key]["rows"].append(value)
        summary[name] = counts
    return first, summary


def explain_split_k(witness, records, source, packed_dir):
    name = witness["name"]
    mono = records[name]
    n, k = mono["n"], mono["k"]
    codes = source.read(name, "U8", (n, k // 2))
    scales = source.read(name + "_scale", "F8_E4M3", (n, k // 16))
    weight_scale = source.read(name + "_scale_2", "F32", ())
    activation_scale = source.read(name.removesuffix("weight") + "input_scale", "F32", ())
    if weight_scale != mono["weight_scale_f32"] or activation_scale != mono["input_scale_f32"]:
        raise ValueError(f"NVIDIA and captured scales differ at {name}")
    path = packed_dir / f"{name}.p4"
    expected_header = struct.pack("<8sQQ", MAGIC, n, k) + weight_scale + activation_scale
    with path.open("rb") as stream:
        if (stream.read(HEADER.size) != expected_header or stream.read(len(codes)) != codes or
                stream.read() != swizzle_scales(scales, n, k)):
            raise ValueError(f"GPU packed weights differ from pinned NVIDIA checkpoint: {name}")
    witness["packed_weight_sha256"] = digest(path)
    values = decode_fp4(mono["activation_e2m1"], mono["activation_ue4m3"])
    for row in witness["rows"]:
        i = row["row"]
        row_codes = codes[i * (k // 2):(i + 1) * (k // 2)]
        row_scales = scales[i * (k // 16):(i + 1) * (k // 16)]
        weights = decode_fp4(row_codes, row_scales)
        products = [a * w for a, w in zip(values, weights, strict=True)]
        exact = math.fsum(products)
        halves = [math.fsum(products[:k // 2]), math.fsum(products[k // 2:])]
        alpha = f32(mono["alpha_f32"])
        row.update(alpha_f32=alpha, exact_rank_sums_f64=halves, exact_full_sum_f64=exact,
                   exact_scaled_bf16=round_bf16(exact * alpha),
                   exact_full_rounded_acc_bf16=round_bf16(round_f32(exact) * alpha),
                   exact_halves_rounded_acc_bf16=round_bf16(round_f32(sum(map(round_f32, halves))) * alpha))


def explain_gate_threshold(name, records, ranks, residuals, source, config):
    mono = records[name]
    layer = int(name.split(".")[2])
    hidden = config["hidden_size"]
    embedding = source.read("model.embed_tokens.weight", "BF16", (config["vocab_size"], hidden),
                            mono["token"], 1)
    state = [bf16(embedding[i:i + 2]) for i in range(0, len(embedding), 2)]
    end = f"model.layers.{layer}.self_attn.o_proj.weight"
    checked = 0
    for projection, record in records.items():
        if not split_k(projection):
            continue
        prior = struct.pack(f"<{hidden}f", *state)
        update = record["output_bf16"]
        state = [round_f32(value + bf16(update[2 * i:2 * i + 2])) for i, value in enumerate(state)]
        after = struct.pack(f"<{hidden}f", *state)
        for rank in range(2):
            if prior != ranks[projection, rank]["residual_before_f32"] or after != residuals[projection, rank]:
                raise ValueError(f"TP1 and TP2 residuals differ before quantization threshold: {projection}")
        checked += 1
        if projection == end:
            break
    weight = source.read(f"model.layers.{layer}.post_attention_layernorm.weight", "BF16", (hidden,))
    total = 0.
    for value in state:
        total += value * value
    inv = 1 / math.sqrt(total / hidden + config["rms_norm_eps"])
    expected_input = struct.pack(f"<{hidden}f",
                                 *(x * inv * bf16(weight[2 * i:2 * i + 2]) for i, x in enumerate(state)))
    if expected_input != mono["input_f32"]:
        raise ValueError(f"TP1 RMSNorm cannot be reproduced from the shared residual: {name}")
    cases = []
    for rank in range(2):
        trial = ranks[name, rank]
        for record in (mono, trial):
            replay = requantize(record | {"input_scale_f32": record["input_scale_f32"].hex()})
            if any(record[field] != codes for field, codes in replay.items()):
                raise ValueError(f"Independent CPU pack differs from CUDA at {name}")
        for byte_index in differences(trial["activation_e2m1"], mono["activation_e2m1"], 1)[:4]:
            a, b = [record["activation_e2m1"][byte_index] for record in (mono, trial)]
            for nibble in range(2):
                codes = [(value >> (4 * nibble)) & 15 for value in (a, b)]
                if codes[0] == codes[1]:
                    continue
                index = byte_index * 2 + nibble
                tensor_scale = f32(mono["input_scale_f32"])
                values = [f32(record["input_f32"][4 * index:4 * index + 4]) for record in (mono, trial)]
                block_scales = [ue4m3(record["activation_ue4m3"][index // 16]) for record in (mono, trial)]
                rounded = list(map(round_bf16, values))
                scaled = [round_f32(round_f32(value / tensor_scale) * round_f32(1 / scale))
                          for value, scale in zip(rounded, block_scales, strict=True)]
                cases.append({"rank": rank, "input_index": index, "input_f32": values, "input_bf16": rounded,
                              "block_scale_ue4m3": block_scales, "tensor_scale_f32": tensor_scale,
                              "scaled_f32": scaled, "e2m1_nibble": codes})
    return {"name": name, "exact_residual_updates_checked_on_both_ranks": checked,
            "tp1_rms_exact_from_shared_residual": True, "operand_cases_tp1_then_tp2": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mono", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--position", type=int, default=0)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("prepare").add_argument("directory", type=Path)
    analysis = modes.add_parser("compare")
    analysis.add_argument("tp2", type=Path)
    analysis.add_argument("--packed", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.source / "config.json").read_text())
    ids, mono_sha, mono = mono_records(args.mono, config, args.position)
    pin = source_pin()
    output = {"input_prefix": ids[:args.position + 1], "position": args.position,
              "tp1_trace_sha256": mono_sha, "source_revision": pin["revision"]}
    if args.mode == "prepare":
        output["replay_operands_sha256"] = prepare(mono, args.directory)
    else:
        ranks, residuals = rank_records(args.tp2, mono, args.position, ids[args.position])
        first, counts = compare(mono, ranks, residuals)
        witness = first.get("same_operands_output_bf16_split_k")
        code = first.get("activation_e2m1")
        gate = (code and code["name"].endswith(".gate_proj.weight") and
                first.get("native_output_bf16", {}).get("name") == code["name"])
        if witness or gate:
            source = Source(args.source, pin)
        if witness:
            explain_split_k(witness, mono, source, args.packed)
        if gate:
            output["gate_threshold"] = explain_gate_threshold(code["name"], mono, ranks, residuals, source, config)
        output.update(tp2_trace_sha256=digest(args.tp2), first=first, projections=counts)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
