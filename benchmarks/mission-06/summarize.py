"""Summarize same-input TP2 comparisons and retain per-token timing samples."""
import argparse
import json
from pathlib import Path
from statistics import median, quantiles


def json_file(path):
    return json.loads(path.read_text())


def series(rows):
    steps = [value for row in rows for value in row["decode_step_ms"]]
    return {"runs": rows, "decode_p50_ms": median(steps),
            "decode_p95_ms": quantiles(steps, n=100, method="inclusive")[94]}


def sampled_memory(manifest):
    gpus = list(zip(*(sample["gpu"] for sample in manifest["samples"]), strict=True))
    return [max(int(gpu["memory.used [MiB]"]) for gpu in timeline) for timeline in gpus]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder
    marker = "M06_RESULT="
    entries = [line[len(marker):] for line in (folder / "sglang-smoke.stdout").read_text().splitlines()
               if line.startswith(marker)]
    external, = map(json.loads, entries)
    result = {"sglang_settings": external["settings"], "sglang_launch_seconds": external["load_seconds"],
              "sglang_peak_sample_mib": sampled_memory(json_file(folder / "sglang-smoke-manifest.json")),
              "contexts": {}}
    for length in external["settings"]["lengths"]:
        rows = [r for r in external["trials"] if r["prompt_tokens"] == length]
        native = []
        native_sets = []
        for i in range(1, external["settings"]["trials"] + 1):
            trial = json_file(folder / f"native-{length}-{i}.json")
            manifest = json_file(folder / f"native-{length}-{i}-manifest.json")
            native.append(trial | {"peak_sample_mib": sampled_memory(manifest)})
            native_sets.append(trial["generated_ids"])
        result["contexts"][length] = {
            "sglang": series(rows), "native": series(native),
            "same_output_ids": all(a["generated_ids"] == b for a, b in zip(rows, native_sets, strict=True))}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
