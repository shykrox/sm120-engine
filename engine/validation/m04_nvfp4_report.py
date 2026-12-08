"""Summarize the common-prefix M04 NVFP4 replay and the preserved M03 traces."""
import argparse
import hashlib
import heapq
import json
import math
import statistics
from pathlib import Path

PROMPT = [155, 284, 220, 17]
CONTINUATION = [15, 15, 15]
STAGES = ["prefill", "decode_1", "decode_2", "decode_3"]
MODES = (
    "reference",
    "weights_only",
    "activations_only",
    "w4a4_fp32_output",
    "w4a4_bf16_output",
)
LOCAL_MODES = (
    "standard_input",
    "weights_only",
    "activations_only",
    "w4a4_fp32_output",
    "w4a4_bf16_output",
    "bf16_output_only",
    "interaction",
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def best_indices(values, count):
    return heapq.nsmallest(count, range(len(values)), key=lambda index: (-values[index], index))


def log_partition(values):
    maximum = max(values)
    return maximum + math.log(math.fsum(math.exp(value - maximum) for value in values))


def paired(reference, trial):
    if len(reference) != len(trial) or not reference:
        raise ValueError("unpaired logits")
    if not all(map(math.isfinite, reference)) or not all(map(math.isfinite, trial)):
        raise ValueError("nonfinite logits")
    error = [x - y for x, y in zip(trial, reference)]
    squared = math.fsum(value * value for value in error)
    reference_squared = math.fsum(value * value for value in reference)
    ref_partition = log_partition(reference)
    trial_partition = log_partition(trial)
    kl = math.fsum(
        math.exp(x - ref_partition) * (x - ref_partition - y + trial_partition)
        for x, y in zip(reference, trial)
    )
    ref_top, trial_top = best_indices(reference, 10), best_indices(trial, 10)
    return {
        "n": len(reference),
        "rms": math.sqrt(squared / len(error)),
        "relative_l2": math.sqrt(squared / reference_squared),
        "max_abs": max(map(abs, error)),
        "kl_reference_candidate": kl,
        "top10_overlap": len(set(ref_top).intersection(trial_top)),
        "reference_argmax": ref_top[0],
        "argmax": trial_top[0],
        "reference_top1_margin": reference[ref_top[0]] - reference[ref_top[1]],
        "top1_margin": trial[trial_top[0]] - trial[trial_top[1]],
    }


def pairs(reference, trial):
    if len(reference) != len(STAGES) or len(trial) != len(STAGES):
        raise ValueError("incomplete replay")
    return dict(zip(STAGES, map(paired, reference, trial), strict=True))


def trace(path):
    document = read(path)
    if document["generated_ids"][:3] != CONTINUATION:
        raise ValueError(f"{path} has a different prefix during decode")
    return [document["prefill_logits"], *document["decode_logits"]]


def layer_metrics(path):
    with path.open() as stream:
        matrices = [json.loads(line) for line in stream]
    if len(matrices) != 4 * 7 + 1 or len({matrix["tensor"] for matrix in matrices}) != len(matrices):
        raise ValueError("incomplete or duplicate projection metrics")
    for matrix in matrices:
        expected_steps = len(STAGES) if matrix["tensor"] == "lm_head.weight" else len(PROMPT + CONTINUATION)
        if len(matrix["tokens"]) != expected_steps:
            raise ValueError("unexpected projection token count")
        expected = set(LOCAL_MODES) | {"global_activation_scale", "activation_scales"}
        legacy = {"adaptive_input", "adaptive_46_bf16_output"}
        if any(not expected <= set(token) or set(token) - expected not in (set(), legacy)
               for token in matrix["tokens"]):
            raise ValueError("unexpected projection ablation modes")
    summary = {}
    for mode in LOCAL_MODES:
        numbers = [
            (token[mode]["relative_l2"], matrix["tensor"], index)
            for matrix in matrices
            for index, token in enumerate(matrix["tokens"])
        ]
        maximum, tensor, step = max(numbers)
        summary[mode] = {
            "comparisons": len(numbers),
            "median_relative_l2": statistics.median(row[0] for row in numbers),
            "min_relative_l2": min(row[0] for row in numbers),
            "max_relative_l2": maximum,
            "max_tensor": tensor,
            "max_entry_index": step,
        }
    return summary, matrices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu_logits", type=Path)
    parser.add_argument("projection_metrics", type=Path)
    parser.add_argument("transformers_trace", type=Path)
    parser.add_argument("m03_native_trace", type=Path)
    parser.add_argument("cpu_binary", type=Path)
    args = parser.parse_args()

    cpu = read(args.cpu_logits)
    if not set(MODES) <= set(cpu) or set(cpu) - set(MODES) not in (set(), {"adaptive_46_bf16_output"}):
        raise ValueError("unexpected CPU replay modes")
    external, native = trace(args.transformers_trace), trace(args.m03_native_trace)
    comparison = {
        mode: pairs(cpu["reference"], cpu[mode])
        for mode in MODES
        if mode != "reference"
    }
    comparison["native_w4a4_m03"] = pairs(cpu["reference"], native)
    validation = pairs(external, cpu["reference"])
    if any(row["n"] != 151936 or row["rms"] > 0.002 or row["max_abs"] > 0.02 or
           row["top10_overlap"] != 10 or row["argmax"] != row["reference_argmax"]
           for row in validation.values()):
        raise ValueError("CPU reference differs from Transformers oracle")
    summary, matrices = layer_metrics(args.projection_metrics)
    document = {
        "prompt_ids": PROMPT,
        "teacher_forced_decode_ids": CONTINUATION,
        "model_revision": "b968826d9c46dd6066d109eabc6255188de91218",
        "sha256": {
            name: sha256(getattr(args, name)) for name in (
                "cpu_logits", "projection_metrics", "transformers_trace", "m03_native_trace", "cpu_binary"
            )
        } | {"cpu_source": sha256(Path(__file__).with_name("m04_nvfp4.cpp"))},
        "cpu_reference_vs_transformers": validation,
        "vs_cpu_reference": comparison,
        "native_w4a4_m03_vs_cpu_w4a4_fp32_output": pairs(cpu["w4a4_fp32_output"], native),
        "native_w4a4_m03_vs_cpu_w4a4_bf16_output": pairs(cpu["w4a4_bf16_output"], native),
        "cpu_w4a4_bf16_output_vs_cpu_w4a4_fp32_output": pairs(
            cpu["w4a4_fp32_output"], cpu["w4a4_bf16_output"]
        ),
        "paired_reference_inputs_summary": summary,
        "paired_reference_inputs": matrices,
    }
    print(json.dumps(document, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
