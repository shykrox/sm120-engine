"""Compare F008 and F009 Feyd89 logits and next IDs at identical forced histories."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys


RUNNER = Path(__file__).resolve().parents[1] / "mission-12/run_profile.py"
VOCABULARY = 248320
MODES = {"f008": "generate-f007-device", "f009": "generate-f009-head"}
# F008 short workload, its frozen audit continuation, and the M10 boundary fixture.
PROMPT = (2229, 5631, 1725, 56485, 13, 1900, 5631, 1725, 56485, 13)
PREFIXES = (PROMPT, PROMPT + (271, 13682, 59, 1272, 313, 220, 16), (0, 42, 17, 42, 248319))


def prefix(value):
    try:
        ids = tuple(int(token) for token in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated token IDs") from error
    if any(not 0 <= token < VOCABULARY for token in ids):
        raise argparse.ArgumentTypeError("token ID outside the Feyd89 vocabulary")
    return ids


def compare_pair(reference_id, candidate_id, reference_logits, candidate_logits):
    equal = reference_logits == candidate_logits
    different_logits = 0
    max_abs = 0.0
    if not equal:
        different_logits = sum(
            reference != candidate
            for reference, candidate in zip(struct.iter_unpack("<I", reference_logits),
                                            struct.iter_unpack("<I", candidate_logits), strict=True)
        )
        max_abs = max(
            abs(reference - candidate)
            for (reference,), (candidate,) in zip(struct.iter_unpack("<f", reference_logits),
                                                  struct.iter_unpack("<f", candidate_logits), strict=True)
        )
    return {
        "ids_match": reference_id == candidate_id,
        "logits_bitwise_match": equal,
        "different_logits": different_logits,
        "logits_max_abs": max_abs,
    }


def run(binary, pack, evidence, mode, ids, timeout):
    stdout = evidence.with_suffix(".json")
    stderr = evidence.with_suffix(".stderr")
    command = [sys.executable, "-B", str(RUNNER), str(binary), str(pack), str(evidence),
               "--mode", mode, "--ids", ",".join(map(str, ids)), "--tokens", "1",
               "--prefill-chunk", "1", "--timeout", str(timeout)]
    with stdout.open("x") as result, stderr.open("x") as error:
        status = subprocess.run(command, stdout=result, stderr=error, check=False)
    if status.returncode:
        raise RuntimeError(f"{evidence.name} exited with code {status.returncode}. See {stderr}")

    manifest = json.loads((evidence / "manifest.json").read_text())
    # C++ prints negative zero as -0. Python otherwise decodes it as the integer 0.
    row = json.loads(stdout.read_text(), parse_int=lambda value: -0.0 if value == "-0" else int(value))
    if (manifest["returncode"] or not manifest["container_removed"] or
            row["backend"] != mode.removeprefix("generate-") or row["layers_executed"] != 40 or
            row["token_ids"] != list(ids) or len(row["generated_ids"]) != 1):
        raise RuntimeError(f"{evidence.name} did not complete the guarded forced history")
    next_id = row["generated_ids"][0]
    logits = row["last_logits"]
    if (type(next_id) is not int or not 0 <= next_id < VOCABULARY or
            len(logits) != VOCABULARY or not all(map(math.isfinite, logits))):
        raise RuntimeError(f"{evidence.name} has an invalid next ID or vocabulary vector")
    encoded = struct.pack(f"<{VOCABULARY}f", *logits)
    return {
        "evidence": evidence.name,
        "binary_sha256": manifest["binary_sha256"],
        "manifest_head": manifest["git_head"],
        "next_id": next_id,
        "logits_sha256_f32le": hashlib.sha256(encoded).hexdigest(),
    }, encoded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="F008 sm120-qwen4-cuda")
    parser.add_argument("candidate", type=Path, help="integrated F009 sm120-qwen4-cuda")
    parser.add_argument("pack", type=Path, help="Feyd89 NInfer entry file")
    parser.add_argument("output", type=Path, help="new directory for evidence and summary.json")
    parser.add_argument("--ids", action="append", type=prefix, metavar="ID,ID,...",
                        help="replace the default histories; repeat to compare multiple prefixes")
    parser.add_argument("--timeout", type=int, default=240, help="seconds per guarded run")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    binaries = {"f008": args.reference.resolve(strict=True), "f009": args.candidate.resolve(strict=True)}
    pack = args.pack.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir()
    cases = []
    for index, ids in enumerate(args.ids or PREFIXES, 1):
        order = tuple(MODES) if index % 2 else tuple(reversed(MODES))
        results = {
            label: run(binaries[label], pack, output / f"case-{index:02d}-{label}", MODES[label],
                       ids, args.timeout)
            for label in order
        }
        reference, reference_logits = results["f008"]
        candidate, candidate_logits = results["f009"]
        comparison = compare_pair(reference["next_id"], candidate["next_id"],
                                  reference_logits, candidate_logits)
        cases.append({"token_ids": ids, "f008": reference, "f009": candidate, "comparison": comparison})
        print(f"case-{index:02d} ids={comparison['ids_match']} "
              f"logits={comparison['logits_bitwise_match']}", flush=True)

    exact = all(case["comparison"]["ids_match"] and case["comparison"]["logits_bitwise_match"]
                for case in cases)
    summary = {"layers": 40, "logits_count": VOCABULARY, "modes": MODES, "all_exact": exact, "cases": cases}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return int(not exact)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, struct.error) as error:
        sys.exit(str(error))
