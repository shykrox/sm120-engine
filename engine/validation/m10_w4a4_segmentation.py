"""Compare TP2 ModelOpt traces of one token on a fixed prompt."""

import argparse
import json
from pathlib import Path
import struct

from m07_p42_trace import f32, model_shapes, requantize
from m09_tp_numerics import (GLOBALS, OPERANDS, PROJECTIONS, bf16_bytes, differences, digest, floats,
                            rank_records, reduce_partials, split_k)


def read_trace(path, shapes, ids, position, chunk):
    projections, residuals = rank_records(path, shapes, position, ids[position], replay=False)
    start = position // chunk * chunk
    expected_shape = min(chunk, len(ids) - start), position - start
    outputs = {}
    for name in shapes:
        ranks = [projections[name, rank] for rank in range(2)]
        for rank, record in enumerate(ranks):
            if (record.get("m", 1), record.get("row", 0)) != expected_shape:
                raise ValueError(f"Unexpected block shape in {path}, {name}, rank {rank}")
            packed = requantize({**record, "input_scale_f32": record["input_scale_f32"].hex()})
            if any(record[field] != packed[field] for field in packed):
                raise ValueError(f"Activation pack differs from CPU in {path}, {name}, rank {rank}")
        if split_k(name):
            alpha = f32(ranks[0]["alpha_f32"])
            _, reduced = reduce_partials(ranks, "partial_f32", alpha)
            for rank, record in enumerate(ranks):
                before = floats(record["residual_before_f32"])
                after = struct.pack(f"<{len(before)}f", *(x + y for x, y in zip(before, reduced, strict=True)))
                if after != residuals[name, rank]:
                    raise ValueError(f"FP32 reduction and BF16 update differ from {path}, {name}, rank {rank}")
            outputs[name] = bf16_bytes(reduced)
        else:
            outputs[name] = b"".join(record["output_bf16"] for record in ranks)
    return projections, residuals, outputs


def compare(shapes, baseline, candidate):
    old_proj, old_residuals, old_outputs = baseline
    new_proj, new_residuals, new_outputs = candidate
    first, totals = {}, {}

    def observe(label, name, rank, offsets, plans=None):
        if not offsets:
            return
        totals[label] = totals.get(label, 0) + len(offsets)
        first.setdefault(label, {"name": name, "rank": rank, "count": len(offsets),
                                 "indices": offsets[:4], "plans": plans})

    for name in shapes:
        output = "partial_f32" if split_k(name) else "output_bf16"
        for rank in range(2):
            key = name, rank
            old, new = old_proj[key], new_proj[key]
            if any(old[field] != new[field] for field in GLOBALS):
                raise ValueError(f"Mismatched recipe for {key}")
            plans = [{"m": record.get("m", 1), "row": record.get("row", 0), **{
                field: record[field] for field in ("n", "k", "algorithm_id", "tile", "split_k", "reduction_scheme")}}
                for record in (old, new)]
            for field in OPERANDS:
                width = 4 if field == "input_f32" else 1
                observe(field, *key, differences(new[field], old[field], width), plans)
            offsets = differences(new[output], old[output], 4 if split_k(name) else 2)
            observe(output, *key, offsets, plans)
            if all(new[field] == old[field] for field in ("activation_e2m1", "activation_ue4m3")):
                observe(f"same_operands_{output}", *key, offsets, plans)
            if split_k(name):
                observe("residual_after_f32", *key, differences(new_residuals[key], old_residuals[key], 4))
        observe("projection_bf16", name, None, differences(new_outputs[name], old_outputs[name], 2))
    return {"first": first, "totals": totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--ids", required=True, type=lambda s: [int(part) for part in s.split(",")])
    parser.add_argument("--position", required=True, type=int)
    parser.add_argument("--baseline-chunk", default=1, type=int)
    parser.add_argument("--candidate-chunk", required=True, type=int)
    args = parser.parse_args()
    if not (0 <= args.position < len(args.ids) and min(args.baseline_chunk, args.candidate_chunk) >= 1):
        parser.error("The position must be within --ids and chunk sizes must be positive")
    config = json.loads(args.config.read_text())
    shapes, _, _ = model_shapes(config)
    ordered = [f"model.layers.{layer}.{projection}.weight" for layer in range(config["num_hidden_layers"])
               for projection in PROJECTIONS]
    records = {name: dict(zip(("n", "k"), shapes[name], strict=True)) for name in ordered}
    baseline = read_trace(args.baseline, records, args.ids, args.position, args.baseline_chunk)
    candidate = read_trace(args.candidate, records, args.ids, args.position, args.candidate_chunk)
    result = compare(records, baseline, candidate)
    result.update(position=args.position, token=args.ids[args.position], checked_projections=len(shapes) * 2,
                  baseline_sha256=digest(args.baseline), candidate_sha256=digest(args.candidate))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
