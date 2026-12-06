"""Summarize guarded generation runs and compare logits on matched histories."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import struct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    args = parser.parse_args()
    base = args.artifacts
    results = {}
    logits = {}
    for manifest_path in sorted(base.glob("*/manifest.json")):
        name = manifest_path.parent.name
        path = base / f"{name}.json"
        if not path.is_file() or not path.stat().st_size:
            continue
        manifest = json.loads(manifest_path.read_text())
        if manifest["returncode"] or not manifest["container_removed"]:
            continue
        row = json.loads(path.read_text())
        vectors = row.pop("last_logits")
        logits[name] = vectors
        tokens = row.pop("token_ids")
        row["input_ids"] = len(tokens)
        row["input_sha256"] = hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()
        row["last_logits_sha256"] = hashlib.sha256(struct.pack(f"<{len(vectors)}f", *vectors)).hexdigest()
        decode = row["decode_ms"]
        row["median_decode_ms"] = statistics.median(decode) if decode else None
        row["decode_range_ms"] = [min(decode), max(decode)] if decode else None
        row["prefill_tokens_per_second"] = len(tokens) * 1000 / row["prefill_ms"]
        row["sampled_peak_gpu_mib"] = [max(int(s["gpu"][i]["memory.used [MiB]"]) for s in manifest["samples"])
                                      for i in (0, 1)]
        row["sampled_peak_gpu_watts"] = [
            max(float(s["gpu"][i]["power.draw [W]"]) for s in manifest["samples"]) for i in (0, 1)
        ]
        row["top5"] = sorted(enumerate(vectors), key=lambda x: (-x[1], x[0]))[:5]
        row["manifest_head"] = manifest["git_head"]
        row["binary_sha256"] = manifest.get("binary_sha256")
        results[name] = row
    pairs = []
    for name, row in results.items():
        ref = {
            "final-grouped": "initial-m12-ple", "final-residual": "final-grouped",
            "final-w4a4": "final-grouped", "final-residual-w4a4": "final-w4a4",
            "late-residual": "final-residual", "late-w4a4": "late-residual",
            "forced-residual-w4a4": "forced-residual",
        }.get(name)
        if name.startswith(("short-chunk-", "ctx512-chunk-", "batch128-", "batch512-")) and not name.endswith("-1"):
            ref = name.rsplit("-", 1)[0] + "-1"
        if name.startswith(("batch2048-", "batch4096-")):
            ref = "ctx" + name[5:-3] + "-chunk-32"
        if name.startswith("late-residual-r"):
            ref = "final-residual"
        if ref not in results:
            continue
        other = results[ref]
        same_history = (row["input_sha256"] == other["input_sha256"] and
                        row["generated_ids"][:-1] == other["generated_ids"][:-1])
        comparison = {"reference": ref, "run": name, "same_history": same_history,
                      "same_output_ids": row["generated_ids"] == other["generated_ids"]}
        if same_history:
            differences = [abs(a - b) for a, b in zip(logits[ref], logits[name], strict=True)]
            comparison["max_abs"] = max(differences)
            comparison["different_logits"] = sum(delta != 0 for delta in differences)
            comparison["rms"] = (sum(delta * delta for delta in differences) / len(differences)) ** 0.5
        pairs.append(comparison)
    print(json.dumps({"runs": results, "comparisons": pairs}, indent=2))


if __name__ == "__main__":
    main()
