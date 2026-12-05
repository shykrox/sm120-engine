"""Reproduce the corpus against the device-resident Qwen path under the GPU guard."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path, default=ROOT / "engine/build/m04-oracle-suite.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kv-nvfp4", action="store_true")
    args = parser.parse_args()
    args.output.mkdir()
    negative = False
    rows = []
    for case in json.loads(args.oracle.read_text()):
        key = case["id"]
        if not key.isascii() or not all(c.isalnum() or c == "-" for c in key):
            raise ValueError(f"Unexpected case identifier {key!r}")
        oracle = args.output / f"{key}-oracle.json"
        oracle.write_text(json.dumps(case, ensure_ascii=False))
        candidate = args.output / f"{key}-resident.json"
        manifest = args.output / f"{key}-manifest.json"
        log = args.output / f"{key}.log"
        options = ["--kv-nvfp4"] if args.kv_nvfp4 else []
        with candidate.open("x") as out, log.open("x") as err:
            subprocess.run([sys.executable, "-B", str(ROOT / "engine/tools/run_cuda.py"),
                            "--resident", "--manifest", str(manifest), *options,
                            "--ids", ",".join(map(str, case["input_ids"])), "--generate", str(case["generate"]),
                            "--logits", "--timings"], stdout=out, stderr=err, check=True)
        quality = subprocess.check_output(
            [sys.executable, "-B", str(ROOT / "engine/validation/quantized.py"), str(candidate), str(oracle)],
            text=True)
        raw = json.loads(candidate.read_text())
        record = {"id": key, "expected": case["expected"], "oracle_text": case["text"],
                  "oracle_matches_target": case["text"].strip().casefold() == case["expected"].casefold(),
                  "input_ids": case["input_ids"], "quality": json.loads(quality),
                  "boundary_bytes": raw["boundary_bytes"], "boundary_transport": raw["boundary_transport"],
                  "decode_step_ms": raw["decode_step_ms"], "manifest": manifest.name}
        negative |= not record["quality"]["baseline_fidelity_gate"]
        rows.append(record)
    print(json.dumps({"kv_nvfp4": args.kv_nvfp4, "all_pass": not negative, "cases": rows},
                     indent=2, ensure_ascii=False))
    return int(negative)

if __name__ == "__main__":
    sys.exit(main())
