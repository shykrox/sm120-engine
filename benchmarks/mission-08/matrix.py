"""Measure guarded SM120 configurations on the same token IDs."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "engine/tools/run_cuda.py"
BATCHED = ["--prefill-chunk", "256", "--prefill-bf16x2", "--prefill-partitioned",
           "--decode-partitioned", "--fused-projections"]
CONFIGS = {
    "bf16-tp1": ["--resident", "--split", "36", "--fused-projections"],
    "bf16-tp2": ["--tp2-nccl", "--collective", "nccl", *BATCHED],
    "modelopt-tp1": ["--modelopt", "Qwen3-8B-modelopt-p42", "--cuda-head"],
    "modelopt-tp2": ["--tp2-modelopt", "Qwen3-8B-modelopt-p42", "--decode-partitioned"],
    "dflash-bf16-tp2": ["--tp2-nccl", "--collective", "nccl", *BATCHED, "--verify-bf16x2",
                       "--dflash2", "/src/checkpoints/Qwen3-8B-DFLASH2"],
}


def summarize(data, input_count):
    generated = data["generated_ids"]
    cycles = data.get("dflash2", {}).get("cycles", [])
    steps = data["decode_step_ms"]
    produced_after_first = max(len(generated) - 1, 0)
    draft_ms = sum(cycle["draft_ms"] for cycle in cycles)
    verify_ms = sum(cycle["target_ms"] for cycle in cycles)
    decode_ms = (draft_ms + verify_ms) if cycles else sum(steps)
    attempted = sum(max(0, len(cycle["target_after_input_ids"]) - 1) for cycle in cycles)
    accepted = sum(cycle["committed_proposals"] for cycle in cycles)
    return {
        "input_count": input_count,
        "generated_ids": generated,
        "load_ms": data["load_ms"],
        "prefill_ms": data["prefill_ms"],
        "first_token_ms": data["first_token_ms"],
        "decode_ms": decode_ms,
        "step_p50_ms": statistics.median(steps) if steps else None,
        "step_p95_ms": (sorted(steps)[(95 * len(steps) + 99) // 100 - 1] if steps else None),
        "output_tokens_per_second": 1000 * produced_after_first / decode_ms if decode_ms else None,
        "draft_ms": draft_ms if cycles else None,
        "verify_ms": verify_ms if cycles else None,
        "attempted": attempted if cycles else None,
        "accepted": accepted if cycles else None,
        "accepted_per_second": 1000 * accepted / decode_ms if cycles and decode_ms else None,
        "explicit_resident_bytes": data.get("resident_bytes"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", nargs="+", required=True, choices=CONFIGS)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ids", help="comma-separated integer token IDs")
    source.add_argument("--length", type=int, help="length of the repeating M07 synthetic sequence")
    parser.add_argument("--generate", type=int, default=32)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    if args.generate < 2 or args.trials < 1:
        parser.error("generate at least two tokens and run at least one trial")
    if args.ids:
        ids = args.ids
        tokens = [int(token) for token in ids.split(",")]
    else:
        if not 1 <= args.length <= 32768:
            parser.error("synthetic sequence length must be between 1 and 32768")
        tokens = ([155, 284, 220, 17] * ((args.length + 3) // 4))[:args.length]
        ids = ",".join(map(str, tokens))
    if any(token < 0 for token in tokens):
        parser.error("token IDs must be nonnegative")
    output = args.output.resolve()
    output.mkdir()
    rows = []
    for trial in range(1, args.trials + 1):
        for case in args.cases:
            stem = f"{case}-{trial}"
            raw = output / f"{stem}.json"
            manifest_path = output / f"{stem}.manifest.json"
            command = [sys.executable, "-B", str(RUNNER), *CONFIGS[case], "--ids", ids,
                       "--generate", str(args.generate), "--timings", "--manifest", str(manifest_path)]
            with raw.open("x") as stdout, (output / f"{stem}.stderr").open("x") as stderr:
                status = subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr).returncode
            row = {"case": case, "trial": trial, "status": status, "raw": raw.name,
                   "manifest": manifest_path.name}
            if status == 0:
                row.update(summarize(json.loads(raw.read_text()), len(tokens)))
                manifest = json.loads(manifest_path.read_text())
                row["binary_sha256"] = manifest["binary_sha256"]
                samples = [gpu for sample in manifest["samples"] for gpu in sample["gpu"]]
                row["sampled_peak_vram_mib"] = {
                    gpu_id: max(int(gpu["memory.used [MiB]"]) for gpu in samples if gpu["index"] == gpu_id)
                    for gpu_id in sorted({gpu["index"] for gpu in samples})
                }
                row["sampled_peak_power_w"] = {
                    gpu_id: max(float(gpu["power.draw [W]"]) for gpu in samples
                                if gpu["index"] == gpu_id and gpu["power.draw [W]"] != "[N/A]")
                    for gpu_id in sorted({gpu["index"] for gpu in samples if gpu["power.draw [W]"] != "[N/A]"})
                }
            rows.append(row)
    summary = {"requested_generation": args.generate, "runs": rows}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))
    return any(row["status"] for row in rows)


if __name__ == "__main__":
    sys.exit(main())
