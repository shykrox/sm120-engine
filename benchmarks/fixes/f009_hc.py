"""Measure four guarded HC builds on the same short Feyd89 input."""

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from f008_analyze import digest


RUNNER = Path(__file__).resolve().parents[1] / "mission-12/run_profile.py"
ORDERS = (
    ("reference", "inject", "normalize", "candidate"),
    ("normalize", "candidate", "reference", "inject"),
    ("candidate", "normalize", "inject", "reference"),
    ("inject", "reference", "candidate", "normalize"),
)


def run(binary, pack, output, tokens):
    for attempt in range(3):
        prefix = output if attempt == 0 else output.with_name(f"{output.name}-retry-{attempt}")
        stdout = prefix.with_suffix(".json")
        stderr = prefix.with_suffix(".stderr")
        command = [sys.executable, "-B", str(RUNNER), str(binary), str(pack), str(prefix),
                   "--mode", "generate-f007-device", "--context", "10", "--tokens", str(tokens)]
        with stdout.open("x") as result, stderr.open("x") as error:
            status = subprocess.run(command, stdout=result, stderr=error, check=False)
        if not status.returncode:
            break
        if attempt == 2 or "nonzero GPU utilization before launch" not in stderr.read_text():
            raise SystemExit(f"{prefix.name} failed with code {status.returncode}. See {stderr}")
        time.sleep(2)

    manifest = json.loads((prefix / "manifest.json").read_text())
    data = json.loads(stdout.read_text())
    if (manifest["returncode"] or not manifest["container_removed"] or
            data["layers_executed"] != 40 or len(data["token_ids"]) != 10 or
            len(data["decode_ms"]) != tokens - 1 or len(data["generated_ids"]) != tokens or
            len(data["last_logits"]) != 248320):
        raise RuntimeError(f"{prefix.name} did not complete the guarded Feyd89 fixture")
    return {
        "evidence": prefix.name,
        "binary_sha256": manifest["binary_sha256"],
        "token_ids": data["token_ids"],
        "generated_ids": data["generated_ids"],
        "logits_sha256_f32le": digest(data["last_logits"]),
        "load_ms": data["load_ms"],
        "prefill_ms": data["prefill_ms"],
        "decode_ms": data["decode_ms"],
        "median_decode_ms": median(data["decode_ms"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="directory containing the four f009-* builds")
    parser.add_argument("pack", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.tokens < 2 or args.repetitions < 1:
        parser.error("at least two emitted tokens and one repetition are required")
    pack = args.pack.resolve(strict=True)
    binaries = {name: (args.build / f"f009-{name}/sm120-qwen4-cuda").resolve(strict=True)
                for name in ORDERS[0]}
    output = args.output.resolve()
    output.mkdir()
    rounds = []
    matches = True
    compared = ("token_ids", "generated_ids", "logits_sha256_f32le")
    for iteration in range(args.repetitions):
        order = ORDERS[iteration % len(ORDERS)]
        samples = {}
        for name in order:
            sample = run(binaries[name], pack, output / f"{iteration + 1}-{name}", args.tokens)
            samples[name] = sample
            print(f"{sample['evidence']} {sample['median_decode_ms']:.3f} ms/token", flush=True)
        reference = samples["reference"]
        for sample in samples.values():
            sample["matches_reference"] = all(sample[key] == reference[key] for key in compared)
            matches &= sample["matches_reference"]
        rounds.append({"order": order, "samples": samples})

    summary = {
        "tokens": args.tokens,
        "matches_reference": matches,
        "median_decode_ms": {name: median(row["samples"][name]["median_decode_ms"] for row in rounds)
                             for name in binaries},
        "rounds": rounds,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not matches:
        raise SystemExit("Generated IDs or logits differ from the F008 references. Evidence retained.")


if __name__ == "__main__":
    main()
