"""Collect guarded Qwen3 candidate traces on prompts already tokenized by the oracle."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from m05_quality import index_traces, validate_corpus

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "engine"
CORPUS = ENGINE / "validation/m05_quality_corpus.json"
CANDIDATES = {
    "pipeline": ["--resident", "--fused-projections"],
    "graphs": ["--resident", "--fused-projections", "--cuda-graphs"],
    "tp2": ["--tp2", "--fused-projections"],
    "packed-w4a4": ["--nvfp4", "--packed", "/src/checkpoints/Qwen3-8B-sm120p41"],
}
EOS = {151643, 151645}


def decode(ids):
    script = """
import json, sys
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(
    '/src/checkpoints/Qwen3-8B', local_files_only=True, trust_remote_code=False)
print(json.dumps(tokenizer.batch_decode(json.load(sys.stdin), skip_special_tokens=True)))
"""
    system = [
        "podman", "run", "--rm", "-i", "--network=none", "--pull=never", "--read-only",
        "-v", f"{ENGINE}:/src:ro,z", "--entrypoint", "/opt/sglang/bin/python",
        "8aeb1595ac55", "-B", "-c", script,
    ]
    return json.loads(subprocess.check_output(system, input=json.dumps(ids), text=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--candidate", choices=CANDIDATES, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    corpus = json.loads(CORPUS.read_text())
    validate_corpus(corpus)
    cases = [case for case in corpus if case["split"] == args.split]
    refs = index_traces(json.loads(args.reference.read_text()), {case["id"] for case in cases})
    args.output.mkdir()
    rows = []
    for case in cases:
        key = case["id"]
        reference = refs[key]
        if reference.get("prompt") != case["prompt"] or reference.get("generate") != case["generate"]:
            raise ValueError(f"{key}: oracle prompt or generation budget differs")
        input_ids = reference["input_ids"]
        raw = args.output / f"{key}.json"
        with raw.open("x") as out, (args.output / f"{key}.log").open("x") as err:
            subprocess.run([
                sys.executable, "-B", str(ENGINE / "tools/run_cuda.py"),
                "--manifest", str(args.output / f"{key}-manifest.json"),
                *CANDIDATES[args.candidate], "--ids", ",".join(map(str, input_ids)),
                "--generate", str(case["generate"]), "--logits", "--timings",
            ], stdout=out, stderr=err, check=True, cwd=ROOT)
        row = json.loads(raw.read_text())
        tokens = row["generated_ids"]
        if not tokens or any(token in EOS for token in tokens[:-1]) or (
                len(tokens) != case["generate"] and tokens[-1] not in EOS):
            raise ValueError(f"{key}: candidate trace ended outside the expected EOS or budget")
        rows.append({**row, "id": key, "input_ids": input_ids})
    for row, text in zip(rows, decode([row["generated_ids"] for row in rows]), strict=True):
        row["text"] = text
    with (args.output / "traces.json").open("x") as out:
        json.dump(rows, out, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
