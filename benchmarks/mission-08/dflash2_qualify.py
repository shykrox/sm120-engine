#!/usr/bin/env python3
"""Verify that tiled top-k and the sequential oracle preserve the DFlash2 trajectory."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mission-07"))
from dflash2_compare import compare, require


def load(path):
    return json.loads(path.read_text())


def trajectory(result):
    cycle_fields = (
        "anchor", "before", "after", "accepted_proposals", "committed_proposals",
        "proposed_ids", "target_after_input_ids", "candidate_ids",
    )
    return [[cycle[field] for field in cycle_fields] for cycle in result["dflash2"]["cycles"]]


def timings(result):
    cycles = result.get("dflash2", {}).get("cycles", [])
    draft = [cycle["draft_ms"] for cycle in cycles]
    target = [cycle["target_ms"] for cycle in cycles]
    steps = result["decode_step_ms"]
    decoded = len(result["generated_ids"]) - 1
    total = sum(draft) + sum(target) + sum(steps)
    return {
        "prefill_ms": result["prefill_ms"],
        "decode_ms": total,
        "confirmed_decode_ms_per_token": total / decoded if decoded else None,
        "first_draft_ms": draft[0] if draft else None,
        "later_draft_median_ms": median(draft[1:]) if len(draft) > 1 else None,
        "first_verify_ms": target[0] if target else None,
        "later_verify_median_ms": median(target[1:]) if len(target) > 1 else None,
        "oracle_ms": sum(cycle.get("sequential_oracle_ms", 0) for cycle in cycles),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for mode in ("greedy", "scan", "tiled", "oracle"):
        parser.add_argument(f"--{mode}", type=Path, required=True)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--window", type=int, default=2048)
    args = parser.parse_args()
    prompt_length = len(load(args.prompt))
    runs = {mode: load(getattr(args, mode)) for mode in ("greedy", "scan", "tiled", "oracle")}
    greedy = runs["greedy"]
    scan = runs["scan"]
    tiled = runs["tiled"]
    oracle = runs["oracle"]
    require(scan["dflash2"]["top_k_backend"] == "scan", "reference is not the scan selector")
    require(tiled["dflash2"]["top_k_backend"] == oracle["dflash2"]["top_k_backend"] == "tiled",
            "expected the tiled selector in both candidate runs")
    reference = {
        mode: compare(result, greedy, None, prompt_length, [151643, 151645])
        for mode, result in runs.items() if mode != "greedy"
    }
    require(reference["oracle"]["all_block_argmax_checked"], "sequential oracle was incomplete")
    require(trajectory(scan) == trajectory(tiled), "tiled selector changed the trajectory or ordered candidates")
    require(trajectory(tiled) == trajectory(oracle), "oracle changed the native target/draft trajectory")
    for mode in ("scan", "tiled", "oracle"):
        cycles = runs[mode]["dflash2"]["cycles"]
        rows = materialized = 0
        for cycle in cycles:
            position = cycle["before"]
            rows += position - max(materialized, position - args.window + 1)
            materialized = position
        require(reference[mode]["conditioned_rows"] == rows,
                f"{mode} conditioned positions outside the committed sliding window")
    print(json.dumps({
        "prompt_length": prompt_length,
        "ordered_candidates_match": True,
        "oracle_trajectory_match": True,
        "qualification": reference,
        "timings": {mode: timings(result) for mode, result in runs.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
