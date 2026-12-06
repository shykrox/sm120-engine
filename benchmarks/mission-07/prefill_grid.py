"""Measure and validate TP2 chunked prefill using the existing GPU guard."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "engine/tools/run_cuda.py"
COMPARE = ROOT / "engine/validation/compare.py"


def measure(path, length, chunk, transport, count, logits, projection, partitioned, resume):
    ids = ",".join(map(str, ([155, 284, 220, 17] * ((length + 3) // 4))[:length]))
    mode = ["--tp2-nccl", "--collective", "nccl"] if transport == "nccl" else ["--tp2"]
    command = [sys.executable, "-B", str(RUNNER), *mode, "--fused-projections",
               "--ids", ids, "--generate", str(count), "--timings",
               "--manifest", str(path.with_suffix(".manifest.json"))]
    if chunk:
        command += ["--prefill-chunk", str(chunk)]
        if projection != "bf16":
            command.append(f"--prefill-{projection}")
        if partitioned:
            command.append("--prefill-partitioned")
    if logits:
        command.append("--logits")
    if resume and path.exists() and path.stat().st_size:
        return json.loads(path.read_text())
    with path.open("w" if resume else "x") as output:
        result = subprocess.run(command, cwd=ROOT, stdout=output)
    if result.returncode:
        raise SystemExit(f"Run failed ({result.returncode}): {path.name}")
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lengths", nargs="+", type=int, required=True)
    parser.add_argument("--chunks", nargs="+", type=int, required=True, help="0 selects sequential prefill")
    parser.add_argument("--transport", choices=("p2p", "nccl"), default="p2p")
    parser.add_argument("--generate", type=int, default=8)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--projection", choices=("bf16", "bf16x2", "simt"), default="bf16")
    parser.add_argument("--partitioned", action="store_true")
    parser.add_argument("--resume", action="store_true", help="reuse nonempty records in an existing output directory")
    parser.add_argument("--check-logits", action="store_true")
    args = parser.parse_args()
    if min(*args.lengths, args.generate, args.trials) < 1 or min(args.chunks) < 0:
        parser.error("lengths, generation budget and trials must be positive, chunks nonnegative")
    if args.check_logits and 0 not in args.chunks:
        parser.error("logit comparison requires the sequential reference chunk 0")
    output = args.output.resolve()
    output.mkdir(exist_ok=args.resume)
    settings = {name: value for name, value in vars(args).items() if name not in ("output", "resume")}
    settings_file = output / "settings.json"
    if settings_file.exists():
        if json.loads(settings_file.read_text()) != settings:
            parser.error("resume requires the original measurement settings")
    else:
        if any(output.glob("length-*.json")):
            parser.error("existing measurement records have no settings manifest")
        settings_file.write_text(json.dumps(settings, indent=2) + "\n")
    rows = []
    for length in args.lengths:
        for trial in range(1, args.trials + 1):
            trials = {}
            for chunk in args.chunks:
                path = output / f"length-{length}-chunk-{chunk}-trial-{trial}.json"
                data = measure(path, length, chunk, args.transport, args.generate, args.check_logits, args.projection,
                               args.partitioned, args.resume)
                trials[chunk] = (path, data)
            for chunk, (path, data) in trials.items():
                row = {key: value for key, value in data.items() if not key.endswith("logits")}
                row.update(length=length, chunk=chunk, trial=trial, raw=path.name)
                if 0 in trials:
                    ref_path, ref_data = trials[0]
                    row["same_ids"] = ref_data["generated_ids"] == data["generated_ids"]
                    if args.check_logits:
                        check = subprocess.run([sys.executable, "-B", str(COMPARE),
                                                str(path), str(ref_path)], text=True, capture_output=True)
                        row["logit_gate"] = check.returncode == 0
                        row["logit_comparison"] = json.loads(check.stdout) if check.stdout else check.stderr.strip()
                rows.append(row)
    print(json.dumps({"transport": args.transport, "projection": args.projection, "partitioned": args.partitioned, "runs": rows}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
