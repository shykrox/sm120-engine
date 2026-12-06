#!/usr/bin/env python3
"""Replay a CPU GDN block on CapyFlash's captured previous-block residuals."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


def residual(path):
    row = np.load(path, allow_pickle=False)
    if row.dtype != np.dtype("<f4") or not np.isfinite(row).all():
        raise ValueError(f"expected finite little-endian FP32 capture in {path}")
    return row.reshape(-1)


def distance(actual, expected):
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError("different residual shape or non-finite result")
    delta = actual - expected
    reference_norm = np.linalg.norm(expected)
    return {"relative_l2": float(np.linalg.norm(delta) / reference_norm) if reference_norm else None,
            "max_abs": float(np.abs(delta).max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("dump", type=Path)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("--layer", type=int, default=4)
    args = parser.parse_args()
    if args.layer <= 0:
        parser.error("replay requires a layer with a previous captured residual")
    cpu = json.loads(args.cpu.read_text())
    count = len(cpu["token_ids"])
    if count == 0:
        parser.error("CPU trace contains no input IDs")
    last_position = count - 1
    frames = []
    for layer in (args.layer - 1, args.layer):
        folder = args.dump / "hidden" / f"L{layer:02d}"
        frames.append([folder / f"p{pos:06d}.npy" for pos in range(count)])
    inputs, expected = ([residual(path) for path in layer] for layer in frames)
    if len({len(row) for row in inputs + expected}) != 1:
        raise ValueError("different residual widths in captures")
    run = subprocess.run([args.probe.resolve(), args.pack.resolve(), str(args.layer)],
                         input=b"".join(row.tobytes() for row in inputs),
                         capture_output=True, check=False)
    if run.returncode:
        raise RuntimeError(run.stderr.decode(errors="replace").strip())
    replay = [json.loads(row) for row in run.stdout.splitlines()]
    if [row["position"] for row in replay] != list(range(count)):
        raise ValueError("replay did not produce one row per captured position")
    reference = cpu["last_position_layers"]
    cpu_full = next(row for row in cpu["evidence"]
                    if row["layer"] == args.layer and row["position"] == last_position)
    comparisons = []
    for position, (row, capy) in enumerate(zip(replay, expected, strict=True)):
        logits = row["router_logits"]
        experts = row["experts"]
        rejected = max(score for expert, score in enumerate(logits) if expert not in experts)
        comparisons.append({"position": position, "experts": experts,
                            "router_margin": logits[experts[-1]] - rejected,
                            "gdn_state_l2": row["gdn_state_l2"],
                            "residual_vs_capy": distance(row["residual"], capy)})
    full_delta = distance(reference[args.layer], expected[-1])
    replay_delta = comparisons[-1]["residual_vs_capy"]
    baseline = full_delta["relative_l2"]
    matched_ratio = replay_delta["relative_l2"] / baseline if baseline else None
    print(json.dumps({
        "layer": args.layer, "token_ids": cpu["token_ids"],
        "capy_metadata": json.loads((args.dump / "meta.json").read_text()),
        "capy_capture_sha256": [[hashlib.sha256(path.read_bytes()).hexdigest() for path in layer]
                                for layer in frames],
        "replay": comparisons,
        "last_position": {"previous_full_cpu_vs_capy": distance(reference[args.layer - 1], inputs[-1]),
                          "full_cpu_vs_capy": full_delta,
                          "matched_input_error_change_factor": matched_ratio,
                          "replay_vs_full_cpu": distance(replay[-1]["residual"], reference[args.layer]),
                          "full_cpu_experts": cpu_full["experts"],
                          "full_cpu_router_margin": cpu_full["router_margin"]},
    }, indent=2))


if __name__ == "__main__":
    main()
