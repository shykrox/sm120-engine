"""Run a frozen exploratory ARC-Challenge validation slice under the GPU guard."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "engine"
PROFILES = {
    "bf16": ["--tp2", "--fused-projections"],
    "m04": ["--nvfp4", "--packed", "/src/checkpoints/Qwen3-8B-sm120p41"],
    "modelopt": ["--modelopt", "Qwen3-8B-modelopt-p42", "--cuda-head"],
    "fos-weights": ["--nvfp4", "--packed", "/src/checkpoints/Qwen3-8B-sm120p41-fouroversix"],
    "fos-both": ["--nvfp4", "--fouroversix", "--packed", "/src/checkpoints/Qwen3-8B-sm120p41-fouroversix"],
    "fouroversix": ["--nvfp4", "--fouroversix", "--packed", "/src/checkpoints/Qwen3-8B-sm120p41-fouroversix"],
}
DECODE = """
import json, sys
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained('/src/checkpoints/Qwen3-8B', local_files_only=True, trust_remote_code=False)
print(json.dumps(t.batch_decode(json.load(sys.stdin), skip_special_tokens=True)))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("profile", choices=PROFILES)
    args = parser.parse_args()
    fixture = args.fixture.read_bytes()
    expected = json.loads((ROOT / "reports/mission-06/arc-selection.json").read_text())
    if hashlib.sha256(fixture).hexdigest() != expected["fixture_sha256"]:
        raise ValueError("fixture mismatch")
    cases = json.loads(fixture)["cases"]
    output = args.output.resolve()
    output.mkdir()
    results = []
    for case in cases:
        key = case["id"]
        with (output / (key + ".json")).open("x") as handle:
            subprocess.run([sys.executable, "-B", str(ENGINE / "tools/run_cuda.py"),
                *PROFILES[args.profile], "--manifest", str(output / (key + "-manifest.json")),
                "--ids", ",".join(map(str, case["input_ids"])), "--generate", "12", "--timings"],
                stdout=handle, cwd=ROOT, check=True)
        results.append(json.loads((output / (key + ".json")).read_text())["generated_ids"])
    if not all(results):
        raise ValueError("missing generation")
    command = [
        "podman", "run", "--rm", "-i", "--network=none", "--pull=never", "--read-only",
        "-v", f"{ENGINE}:/src:ro,z", "--entrypoint", "/opt/sglang/bin/python",
        "8aeb1595ac55", "-B", "-c", DECODE,
    ]
    text = json.loads(subprocess.check_output(command, input=json.dumps(results), text=True))
    verdicts = []
    for case, ids, response in zip(cases, results, text, strict=True):
        match = re.fullmatch(r"FINAL:\s*([A-Z0-9])\s*[.]?", response.strip(), re.IGNORECASE)
        label = match.group(1).upper() if match else None
        verdicts.append({"id": case["id"], "response": response, "ids": ids,
                         "valid": label in case["labels"], "correct": label == case["answer"]})
    print(json.dumps({"profile": args.profile, "fixture": expected["fixture_sha256"],
                      "correct": sum(row["correct"] for row in verdicts),
                      "count": len(verdicts), "cases": verdicts}, indent=2))


if __name__ == "__main__":
    main()
