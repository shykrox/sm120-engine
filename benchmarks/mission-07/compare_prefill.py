"""Join native prefill and SGLang warm TTFT records without conflating the metrics."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("sglang", type=Path)
    args = parser.parse_args()
    native = json.loads(args.native.read_text())
    external = json.loads(args.sglang.read_text())
    fields = (
        "ids", "chunk", "trial", "native_load_ms", "native_prefill_ms",
        "native_decode_p50_ms", "sglang_ttft_p50_ms", "sglang_decode_p50_ms",
        "greedy_ids_equal", "native_kv", "sglang_kv",
    )
    writer = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for entry in native["runs"]:
        trials = [trial for trial in external["trials"] if trial["prompt_tokens"] == entry["length"]]
        if not trials or not entry["decode_step_ms"] or any(not trial["decode_step_ms"] for trial in trials):
            raise ValueError(f"Missing paired trial or decode data at {entry['length']} IDs")
        expected = entry["generated_ids"]
        writer.writerow({
            "ids": entry["length"], "chunk": entry["chunk"], "trial": entry["trial"],
            "native_load_ms": round(entry["load_ms"], 3),
            "native_prefill_ms": round(entry["prefill_ms"], 3),
            "native_decode_p50_ms": round(median(entry["decode_step_ms"]), 3),
            "sglang_ttft_p50_ms": round(median(t["ttft_ms"] for t in trials), 3),
            "sglang_decode_p50_ms": round(median(median(t["decode_step_ms"]) for t in trials), 3),
            "greedy_ids_equal": all(expected == t["generated_ids"] for t in trials),
            "native_kv": entry["kv_format"], "sglang_kv": external["settings"]["kv_dtype"],
        })


if __name__ == "__main__":
    main()
