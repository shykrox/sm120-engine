"""Recompute the F006 GDN alpha diagnosis from a guarded run's combined log."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal, localcontext
from functools import cache
import hashlib
import json
from pathlib import Path
import re
import struct


TRACE = "F007_GDN_ALPHA,"
STAGES = ("control", "inner_exp", "correction", "softplus", "scale", "decay", "alpha")
PREP = re.compile(r"F006_PREP stage=(\d+) elements=(\d+) different=(\d+) max_abs=(\S+)")
GATE = re.compile(r"F006_GATE elements=(\d+) different=(\d+) max_abs=(\S+)")


def f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def f32_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


@cache
def rounded_exp(bits):
    # The sampled exponential outputs are in [0, 1]. Choose the closest
    # binary32 neighbor in Decimal to avoid rounding via binary64 at a midpoint.
    with localcontext() as context:
        context.prec = 96
        value = Decimal.from_float(f32(bits)).exp()
        center = f32_bits(float(value))
        neighbors = range(max(0, center - 1), center + 2)
        return min(neighbors, key=lambda x: (abs(Decimal.from_float(f32(x)) - value), x % 2))


def inspect(log, manifest):
    raw = log.read_bytes()
    run = json.loads(manifest.read_text())
    if run["returncode"] != 0 or not run["container_removed"]:
        raise ValueError(f"{manifest}: guarded generation did not finish and clean up")

    coordinates = defaultdict(set)
    counters = defaultdict(Counter)
    patterns = Counter()
    prep_counts = Counter()
    prep_differences = Counter()
    mismatches = []
    generation = None
    alpha_max_abs = 0.0
    alpha_max_ulp = 0
    for line in raw.decode().splitlines():
        if match := PREP.fullmatch(line):
            stage, elements, different = map(int, match.groups()[:3])
            if stage == 3 and elements != 32:
                raise ValueError(f"unexpected alpha width {elements}")
            prep_counts[str(stage)] += 1
            prep_differences[str(stage)] += different
        elif match := GATE.fullmatch(line):
            prep_counts["gate"] += 1
            prep_differences["gate"] += int(match[2])
        elif line.startswith("{"):
            generation = json.loads(line)
        if not line.startswith(TRACE):
            continue
        fields = line.removeprefix(TRACE).split(",")
        if len(fields) != 4 + 3 + 2 * len(STAGES):
            raise ValueError(f"invalid alpha trace line: {line}")
        position, layer, gpu, head = map(int, fields[:4])
        if head in coordinates[position, layer]:
            raise ValueError(f"duplicate alpha record for {position}, {layer}, {head}")
        coordinates[position, layer].add(head)
        projected_a, a_log, dt_bias = fields[4:7]
        cpu = dict(zip(STAGES, map(lambda x: int(x, 16), fields[7:14]), strict=True))
        device = dict(zip(STAGES, map(lambda x: int(x, 16), fields[14:]), strict=True))
        different = tuple(stage for stage in STAGES if cpu[stage] != device[stage])
        patterns["+".join(different) or "identical"] += 1
        for stage in different:
            counters["stage_mismatches"][stage] += 1

        # Set the sign bit for -abs(control). The outer exponential uses the saved decay.
        inner_cpu = rounded_exp(cpu["control"] | 0x80000000)
        inner_device = rounded_exp(device["control"] | 0x80000000)
        alpha_cpu = rounded_exp(cpu["decay"])
        alpha_device = rounded_exp(device["decay"])
        for side, observed, inner, outer in (
            ("cpu", cpu, inner_cpu, alpha_cpu),
            ("gpu", device, inner_device, alpha_device),
        ):
            counters["nonnearest_exp"][f"{side}_inner_exp"] += observed["inner_exp"] != inner
            counters["nonnearest_exp"][f"{side}_alpha"] += observed["alpha"] != outer
        counters["counterfactual"]["rounded_cpu_decay_exp_differs_from_gpu_alpha"] += (
            alpha_cpu != device["alpha"]
        )
        if "alpha" in different:
            alpha_max_abs = max(alpha_max_abs, abs(f32(cpu["alpha"]) - f32(device["alpha"])))
            alpha_max_ulp = max(alpha_max_ulp, abs(cpu["alpha"] - device["alpha"]))

        if different:
            mismatches.append({
                "position": position, "layer": layer, "device": gpu, "head": head,
                "first_different_stage": different[0],
                "projected_a": projected_a, "a_log": a_log, "dt_bias": dt_bias,
                "cpu": dict(zip(STAGES, fields[7:14], strict=True)),
                "gpu": dict(zip(STAGES, fields[14:], strict=True)),
                "decimal_nearest_fp32": {
                    "cpu_inner_exp": f"{inner_cpu:08x}", "gpu_inner_exp": f"{inner_device:08x}",
                    "cpu_decay_exp": f"{alpha_cpu:08x}", "gpu_decay_exp": f"{alpha_device:08x}",
                },
            })

    if generation is None or generation.get("backend") != "f006-device":
        raise ValueError(f"{log}: missing F006 generation result")
    positions = len(generation["token_ids"]) + max(0, len(generation["generated_ids"]) - 1)
    layers = {layer for _, layer in coordinates}
    pairs = {(position, layer) for position in range(positions) for layer in layers}
    if (len(layers) != 30 or set(coordinates) != pairs
            or any(heads != set(range(32)) for heads in coordinates.values())):
        raise ValueError(f"{log}: incomplete 30-layer, 32-head trace for {positions} positions")
    if prep_counts != {stage: len(pairs) for stage in ("0", "1", "2", "3", "4", "gate")}:
        raise ValueError(f"{log}: incomplete F006 preparation/gate trace")
    if prep_differences["3"] != counters["stage_mismatches"]["alpha"]:
        raise ValueError(f"{log}: F006 alpha buffer and F007 alpha trace disagree")
    return {
        "git_head": run["git_head"],
        "binary_sha256": run["binary_sha256"],
        "trace_sha256": hashlib.sha256(raw).hexdigest(),
        "input_ids": generation["token_ids"],
        "generated_ids": generation["generated_ids"],
        "positions": positions,
        "gdn_layers": len(layers),
        "alpha_values": sum(patterns.values()),
        "f006_buffer_mismatches": dict(prep_differences),
        "stage_mismatches": {stage: counters["stage_mismatches"][stage] for stage in STAGES},
        "difference_patterns": dict(patterns),
        "nonnearest_exp": dict(counters["nonnearest_exp"]),
        "counterfactual": dict(counters["counterfactual"]),
        "alpha_max_abs": alpha_max_abs,
        "alpha_max_ulp": alpha_max_ulp,
        "mismatches": mismatches,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path, help="logs with sibling <stem>/manifest.json")
    args = parser.parse_args()
    results = {log.stem: inspect(log, log.with_suffix("") / "manifest.json") for log in args.logs}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
