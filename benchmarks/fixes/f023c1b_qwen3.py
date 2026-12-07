#!/usr/bin/env python3
"""Compare two Qwen3 TP2 builds on the pinned M07 DFlash2 generation fixture."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/mission-08"))
from dflash2_qualify import compare, require, trajectory

sys.path.insert(0, str(ROOT / "benchmarks/mission-06"))
from run_sglang import guard

REFERENCE = ROOT / "reports/mission-06/dflash2-native-input.json"
EOS = [151643, 151645]
VOCAB_SIZE = 151936


def run_tp2(binary, checkpoints, path, ids, count, draft):
    name = f"f023c1b-qwen3-{uuid4().hex[:12]}"
    command = [
        "podman", "run", "--rm", "--name", name, "--pull=never", "--network=none",
        "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--device", "nvidia.com/gpu=all", "--memory=42g", "--env", "OMP_NUM_THREADS=4",
        "-v", f"{binary}:/tp2:ro,z", "-v", f"{checkpoints}:/checkpoints:ro",
        "--entrypoint", "/tp2", guard.IMAGE, "/checkpoints/Qwen3-8B",
        "--collective", "p2p", "--fused-projections", "--ids", ",".join(map(str, ids)),
        "--generate", str(count), "--timings",
    ]
    if draft:
        command += ["--dflash2", "/checkpoints/Qwen3-8B-DFLASH2",
                    "--dflash2-trace", "--verify-sequential"]
    else:
        command.append("--logits")
    manifest = path.with_suffix(".manifest.json")
    # The helper's child inherits these descriptors and writes runtime JSON and stderr separately.
    worker = (
        "import json, sys; from pathlib import Path; from run_sglang import run_guarded; "
        "sys.exit(run_guarded(json.loads(sys.argv[3]), sys.argv[1], Path(sys.argv[2])))"
    )
    with path.open("x") as out, path.with_suffix(".stderr").open("x") as err:
        run = subprocess.run(
            [sys.executable, "-B", "-c", worker, name, str(manifest), json.dumps(command)],
            cwd=ROOT / "benchmarks/mission-06", stdout=out, stderr=err, check=False,
        )
    if run.returncode:
        raise RuntimeError(f"{path.stem} failed with status {run.returncode}; see {path.with_suffix('.stderr')}")
    require(json.loads(manifest.read_text())["container_removed"], f"{name} was not removed")
    return json.loads(path.read_text())


def check_results(baseline, candidate, reference):
    expected_ids = reference["sglang_generated_ids"]
    qualifications = {}
    for label, (draft, greedy) in (("baseline", baseline), ("candidate", candidate)):
        result = compare(draft, greedy, reference, len(reference["prompt_ids"]), EOS)
        require(result["sglang_generated_ids_match"], f"{label} differs from the pinned SGLang generation")
        require(result["sglang_first_anchor_match"] and result["sglang_first_proposal_match"],
                f"{label} differs from the pinned first SGLang proposal")
        require(result["all_block_argmax_checked"], f"{label} has an incomplete sequential oracle")
        qualifications[label] = result

    require(trajectory(baseline[0]) == trajectory(candidate[0]),
            "DFlash2 cycles differ in ordered candidates, proposals, target argmax, or rollback")
    for key in ("rank", "block_size", "top_k_backend", "conditioned_rows", "capture_boundaries"):
        require(baseline[0]["dflash2"][key] == candidate[0]["dflash2"][key], f"DFlash2 {key} differs")

    base_rows = [baseline[1]["prefill_logits"], *baseline[1]["decode_logits"]]
    candidate_rows = [candidate[1]["prefill_logits"], *candidate[1]["decode_logits"]]
    require(len(base_rows) == len(candidate_rows) == len(expected_ids), "greedy logits are incomplete")
    for index, (base, new, token) in enumerate(zip(base_rows, candidate_rows, expected_ids, strict=True)):
        require(len(base) == len(new) == VOCAB_SIZE, f"greedy row {index} has the wrong vocabulary size")
        require(all(map(math.isfinite, base)) and all(map(math.isfinite, new)),
                f"greedy row {index} contains non-finite logits")
        require(base == new, f"greedy logits differ at row {index}")
        require(max(range(VOCAB_SIZE), key=base.__getitem__) == token,
                f"greedy row {index} does not match the emitted token")
    return {
        "prompt_ids": reference["prompt_ids"],
        "qualification": qualifications,
        "dflash2_trajectories_equal": True,
        "greedy_logit_rows_equal": len(base_rows),
        "logits_per_row": VOCAB_SIZE,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="TP2 binary built from the baseline revision")
    parser.add_argument("candidate", type=Path, help="TP2 binary built from the candidate revision")
    parser.add_argument("output", type=Path, help="new directory for raw output, manifests and summary")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "engine/checkpoints")
    args = parser.parse_args()
    binaries = {label: getattr(args, label).resolve() for label in ("baseline", "candidate")}
    for binary in binaries.values():
        if not binary.is_file():
            parser.error(f"TP2 binary missing: {binary}")
    checkpoints = args.checkpoints.resolve()
    for model in ("Qwen3-8B", "Qwen3-8B-DFLASH2"):
        if not (checkpoints / model / "config.json").is_file():
            parser.error(f"checkpoint config missing: {checkpoints / model / 'config.json'}")
    output = args.output.resolve()
    output.mkdir()
    reference = json.loads(REFERENCE.read_text())
    provenance = {}
    for label, binary in binaries.items():
        with binary.open("rb") as stream:
            provenance[label] = {"path": str(binary), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}

    ids, count = reference["prompt_ids"], len(reference["sglang_generated_ids"])
    drafts = {label: run_tp2(binary, checkpoints, output / f"{label}-dflash2.json", ids, count, draft=True)
              for label, binary in binaries.items()}
    greedy = {label: run_tp2(binary, checkpoints, output / f"{label}-greedy.json", ids, count, draft=False)
              for label, binary in binaries.items()}
    summary = check_results((drafts["baseline"], greedy["baseline"]),
                            (drafts["candidate"], greedy["candidate"]), reference)
    summary.update(binaries=provenance, checkpoints=str(checkpoints), reference=str(REFERENCE))
    serialized = json.dumps(summary, indent=2) + "\n"
    with (output / "summary.json").open("x") as stream:
        stream.write(serialized)
    print(serialized, end="")


if __name__ == "__main__":
    main()
