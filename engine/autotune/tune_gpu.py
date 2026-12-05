"""Profile whole-path GPU candidates under the existing production guard."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "engine/build"
CHECKPOINT = ROOT / "reports/mission-03/qwen-source.json"
PACK = ROOT / "engine/checkpoints/Qwen3-8B-sm120p41/manifest.json"
CASES = {
    "host-bf16": ("sm120-cuda", []),
    "resident-bf16": ("sm120-resident", ["--resident"]),
    "resident-graphs": ("sm120-resident", ["--resident", "--fused-projections", "--cuda-graphs"]),
    "tp2-fused": ("sm120-tp2", ["--tp2", "--fused-projections"]),
    "resident-fused": ("sm120-resident", ["--resident", "--fused-projections"]),
    "resident-split-12": ("sm120-resident", ["--resident", "--split", "12"]),
    "resident-split-24": ("sm120-resident", ["--resident", "--split", "24"]),
    "resident-kv-nvfp4": ("sm120-resident", ["--resident", "--kv-nvfp4"]),
    "packed-w4a4": ("sm120-cuda", ["--nvfp4", "--packed", "/src/checkpoints/Qwen3-8B-sm120p41"]),
}

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def identity(names, oracle):
    devices = subprocess.check_output([
        "nvidia-smi", "--query-gpu=uuid,pci.bus_id,name,compute_cap,memory.total,driver_version",
        "--format=csv,noheader,nounits"], text=True).splitlines()
    return {"gpus": devices, "kernel": platform.release(),
            "checkpoint_sha256": digest(CHECKPOINT), "oracle_sha256": digest(oracle),
            "image": "711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60",
            "ids": [155, 284, 220, 17], "generate": 4,
            "recipes": {name: CASES[name][1] for name in names},
            "binaries": {name: digest(BUILD / CASES[name][0]) for name in names},
            "packed_manifest_sha256": digest(PACK) if "packed-w4a4" in names else None}

def measure(name, folder, count, oracle):
    args = CASES[name][1]
    result = []
    for trial in range(count):
        raw = folder / f"{name}-{trial}.json"
        log = folder / f"{name}-{trial}.log"
        manifest = folder / f"{name}-{trial}-manifest.json"
        with raw.open("x") as out, log.open("x") as err:
            outcome = subprocess.run([
                sys.executable, "-B", str(ROOT / "engine/tools/run_cuda.py"), "--manifest", str(manifest),
                *args, "--ids", "155,284,220,17", "--generate", "4", "--logits", "--timings",
            ], stdout=out, stderr=err, check=False)
        if outcome.returncode:
            result.append({"status": "execution-failed", "returncode": outcome.returncode})
            continue
        oracle_result = subprocess.run([
            sys.executable, "-B", str(ROOT / "engine/validation/compare.py"), str(raw), str(oracle)
        ], capture_output=True, text=True, check=False)
        data = json.loads(raw.read_text())
        result.append({"status": "accepted" if oracle_result.returncode == 0 else "quality-failed",
                       "decode_step_ms": data["decode_step_ms"], "first_token_ms": data["first_token_ms"],
                       "resident_bytes": data.get("resident_bytes"),
                       "quality": json.loads(oracle_result.stdout) if oracle_result.stdout else oracle_result.stderr,
                       "manifest": manifest.name})
    return result

def pareto_profiles(eligible, measurements):
    points = {}
    for name, decode_ms in eligible.items():
        trials = measurements[name]
        if all(trial["resident_bytes"] for trial in trials):
            points[name] = (
                decode_ms,
                statistics.median(trial["first_token_ms"] for trial in trials),
                max(max(trial["resident_bytes"]) for trial in trials),
            )
    return {
        name: dict(zip(("decode_ms", "ttft_ms", "max_device_explicit_bytes"), point))
        for name, point in points.items()
        if not any(all(a <= b for a, b in zip(other, point)) and other != point
                   for other in points.values())
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--cases", nargs="+", choices=CASES,
                        default=["host-bf16", "resident-bf16", "packed-w4a4"])
    parser.add_argument("--oracle", type=Path, default=BUILD / "oracle-first.json")
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--output", type=Path, help="unique measurement directory")
    actions.add_argument("--resolve", type=Path, help="resolve a profile or report the conservative fallback")
    actions.add_argument("--launch", type=Path, help="run the fixed fixture with the resolved profile")
    args = parser.parse_args()
    if args.resolve or args.launch:
        record = json.loads((args.resolve or args.launch).read_text())
        profile = record["selected"]
        names = list(record["measurements"])
        valid = (profile in CASES and profile in record["admissible_decode_medians_ms"] and
                 all(name in CASES for name in names) and
                 all((BUILD / CASES[name][0]).exists() for name in names) and
                 ("packed-w4a4" not in names or PACK.exists()) and
                 record["identity"] == identity(names, args.oracle))
        selected = profile if valid else "host-bf16"
        decision = json.dumps({"profile": selected, "fallback": not valid})
        if args.resolve:
            print(decision)
            return
        print(decision, file=sys.stderr)
        subprocess.run([sys.executable, "-B", str(ROOT / "engine/tools/run_cuda.py"),
                        *CASES[selected][1], "--ids", "155,284,220,17", "--generate", "4", "--timings"],
                       check=True)
        return
    if not 2 <= args.trials <= 10:
        parser.error("Use 2–10 independent trials")
    names = list(dict.fromkeys(args.cases))
    signature = identity(names, args.oracle)
    args.output.mkdir()
    measurements = {name: measure(name, args.output, args.trials, args.oracle) for name in names}
    if signature != identity(names, args.oracle):
        raise SystemExit("Hardware or software identity changed during evaluation")
    eligible = {name: statistics.median(statistics.median(t["decode_step_ms"]) for t in trials)
                for name, trials in measurements.items()
                if all(t["status"] == "accepted" and t["decode_step_ms"] for t in trials)}
    record = {"identity": signature, "trials_per_candidate": args.trials, "measurements": measurements,
              "admissible_decode_medians_ms": eligible,
              "resident_pareto_profiles": pareto_profiles(eligible, measurements),
              "selected": min(eligible, key=eligible.get) if eligible else None}
    (args.output / "profile.json").write_text(json.dumps(record, indent=2) + "\n")
    if eligible:
        print(record["selected"])
    else:
        sys.exit("No admissible profile; keep the verified reference configuration")

if __name__ == "__main__":
    main()
