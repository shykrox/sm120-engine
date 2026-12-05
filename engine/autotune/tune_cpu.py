"""Tune CPU thread count for a fixed Qwen validation fixture."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "engine/build/cpu-profile.json")
    args = parser.parse_args()
    if args.repeats < 2 or any(t < 1 or t > len(os.sched_getaffinity(0)) for t in args.threads):
        parser.error("Use at least two repeats and a thread count within the process affinity")
    exe = ROOT / "engine/build/sm120-run"
    source = ROOT / "engine/checkpoints/Qwen3-8B"
    oracle = ROOT / "engine/build/oracle-first.json"
    cpu = next(l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
               if l.startswith("model name"))
    with exe.open("rb") as stream:
        binary_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    identity = {"engine_sha256": binary_hash, "checkpoint": json.loads(
        (source / "provenance.json").read_text())["revision"],
        "cpu": cpu, "kernel": platform.release(), "affinity": sorted(os.sched_getaffinity(0)),
        "layout": "safetensors-bf16-to-f32", "input_ids": [155, 284, 220, 17], "generate": 4}
    measurements = []
    for threads in dict.fromkeys(args.threads):
        samples = []
        for _ in range(args.repeats):
            content = subprocess.check_output(
                [str(exe), str(source), "--ids", "155,284,220,17", "--generate", "4", "--logits", "--timings"],
                env={**os.environ, "OMP_NUM_THREADS": str(threads)}, timeout=180)
            data = json.loads(content)
            with tempfile.TemporaryFile() as output:
                output.write(content)
                output.seek(0)
                comparison = subprocess.run(
                    [sys.executable, str(ROOT / "engine/validation/compare.py"), "/dev/stdin", str(oracle)],
                    stdin=output, capture_output=True, text=True, timeout=60, check=False)
            samples.append({"prefill_ms": data["prefill_ms"], "decode_step_ms": data["decode_step_ms"],
                            "accepted": comparison.returncode == 0,
                            "accuracy": json.loads(comparison.stdout) if comparison.stdout else comparison.stderr})
        ok = all(s["accepted"] and s["decode_step_ms"] for s in samples)
        measurements.append({"threads": threads, "samples": samples,
                             "median_decode_ms": statistics.median(
                                 statistics.median(s["decode_step_ms"]) for s in samples) if ok else None})
    eligible = [r for r in measurements if r["median_decode_ms"] is not None]
    if not eligible:
        raise SystemExit("No accepted runtime profile; existing output preserved")
    selected = min(eligible, key=lambda x: x["median_decode_ms"])
    result = {"identity": identity, "threads": selected["threads"], "measurements": measurements}
    output = args.output.resolve()
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, prefix=".m03-profile-", delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(result, stream, indent=2)
            stream.write("\n")
            stream.flush()
            temp.replace(output)
        finally:
            temp.unlink(missing_ok=True)

if __name__ == "__main__":
    main()
