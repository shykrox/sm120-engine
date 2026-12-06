"""Summarize guarded matrix-grid captures, retaining generation divergence."""
import argparse
import json
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    args = parser.parse_args()
    rows = []
    for path in sorted(args.captures.glob("*-*.json")):
        if path.name.endswith(".manifest.json"):
            continue
        chunk, trial = map(int, path.stem.split("-"))
        run = json.loads(path.read_bytes())
        manifest = json.loads(path.with_suffix(".manifest.json").read_bytes())
        if manifest["returncode"] or not manifest["container_removed"]:
            raise ValueError(f"incomplete guarded run: {path.name}")
        samples = [gpu for sample in manifest["samples"] for gpu in sample["gpu"]]
        devices = sorted({gpu["index"] for gpu in samples})
        rows.append({
            "chunk": chunk, "trial": trial, "backend": run["prefill_projection"],
            "generated_ids": run["generated_ids"], "prefill_ms": run["prefill_ms"],
            "load_ms": run["load_ms"], "ttft_ms": run["first_token_ms"],
            "decode_step_ms": run["decode_step_ms"],
            "decode_p50_ms": statistics.median(run["decode_step_ms"]),
            "binary_sha256": manifest["binary_sha256"],
            "peak_vram_mib": {d: max(int(gpu["memory.used [MiB]"]) for gpu in samples if gpu["index"] == d)
                              for d in devices},
            "peak_power_w": {d: max(float(gpu["power.draw [W]"]) for gpu in samples
                                    if gpu["index"] == d and gpu["power.draw [W]"] != "[N/A]")
                             for d in devices},
        })
    for row in rows:
        reference, = (r["generated_ids"] for r in rows if r["chunk"] == 0 and r["trial"] == row["trial"])
        first = next((i for i, (a, b) in enumerate(zip(reference, row["generated_ids"])) if a != b),
                     min(len(reference), len(row["generated_ids"])))
        row["matching_prefix_ids"] = first
        row["exact_generated_ids"] = reference == row["generated_ids"]
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
