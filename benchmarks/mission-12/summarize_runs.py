"""Summarize measured modes without comparing logits across unequal trajectories."""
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
    runs = [
        ("m11-replay", "m11-replay.manifest.json"),
        ("index", "index-run/manifest.json"),
        ("dual-ops", "run-dual-ops/manifest.json"),
        *[(f"m12-{name}", f"run-m12-{name}/manifest.json") for name in
          ("resident", "hc", "dense", "qsa", "shared", "routed", "greedy", "greedy-r2", "greedy-r3",
           "router", "fast", "fast-r2", "fast-r3")],
        ("m12-ple", "m12-ple/manifest.json"),
        ("forced-m12-ple", "forced-m12-ple/manifest.json"),
        ("context-512", "context-512/manifest.json"),
        ("context-2048", "context-2048/manifest.json"),
        ("context-4096", "context-4096/manifest.json"),
        ("forced-m12-greedy", "forced-m12-greedy/manifest.json"),
        ("forced-m12-fast", "forced-m12-fast/manifest.json"),
    ]
    evidence = {}
    vectors = {}
    for name, manifest_path in runs:
        result_path = base / f"{name}.json"
        if not result_path.exists() or not result_path.stat().st_size:
            continue
        result = json.loads(result_path.read_text())
        manifest = json.loads((base / manifest_path).read_text())
        assert manifest["returncode"] == 0 and manifest["container_removed"]
        vectors[name] = logits = result.pop("last_logits")
        result["logits_sha256"] = hashlib.sha256(struct.pack(f"<{len(logits)}f", *logits)).hexdigest()
        result["input_size"] = len(result["token_ids"])
        if result["input_size"] > 20:
            del result["token_ids"]
        if result["decode_ms"]:
            result["decode_median_ms"] = statistics.median(result["decode_ms"])
            result["decode_range_ms"] = [min(result["decode_ms"]), max(result["decode_ms"])]
            result["decode_first_ms"] = result["decode_ms"][0]
            if len(result["decode_ms"]) > 1:
                result["decode_median_after_first_ms"] = statistics.median(result["decode_ms"][1:])
        result["gpu_peak_mib"] = [max(int(s["gpu"][i]["memory.used [MiB]"]) for s in manifest["samples"])
                                  for i in (0, 1)]
        result["manifest_head"] = manifest["git_head"]
        result["artifact_sha256"] = hashlib.sha256(result_path.read_bytes()).hexdigest()
        result["top5"] = sorted(enumerate(logits), key=lambda x: (-x[1], x[0]))[:5]
        evidence[name] = result

    pairs = [("m11-replay", "index"), ("dual-ops", "m12-resident"),
             ("m12-shared", "m12-routed"), ("m12-routed", "m12-greedy"),
             ("m12-greedy", "m12-greedy-r2"), ("m12-greedy", "m12-greedy-r3"),
             ("m12-router", "m12-fast"), ("forced-m12-greedy", "forced-m12-fast"),
             ("forced-m12-fast", "forced-m12-ple")]
    comparisons = []
    for a, b in pairs:
        if a not in evidence or b not in evidence:
            continue
        same_history = (evidence[a]["token_ids"] == evidence[b]["token_ids"] and
                        evidence[a]["generated_ids"][:-1] == evidence[b]["generated_ids"][:-1])
        row = {"a": a, "b": b, "same_input_to_last_head": same_history,
               "same_outputs": evidence[a]["generated_ids"] == evidence[b]["generated_ids"]}
        if same_history:
            differences = [abs(x - y) for x, y in zip(vectors[a], vectors[b], strict=True)]
            row.update(max_abs=max(differences), different_logits=sum(x != 0 for x in differences),
                       rms=(sum(x*x for x in differences) / len(differences)) ** 0.5)
        comparisons.append(row)
    print(json.dumps({"runs": evidence, "comparisons": comparisons}, indent=2))


if __name__ == "__main__":
    main()
