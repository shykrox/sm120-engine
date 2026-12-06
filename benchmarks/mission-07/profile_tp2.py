"""Profile one TP2 request under the shared production guard."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/mission-06"))
from run_sglang import guard, run_guarded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--ids-file", type=Path)
    parser.add_argument("--chunk", type=int)
    parser.add_argument("--compensated", action="store_true")
    parser.add_argument("--partitioned", action="store_true")
    parser.add_argument("--transport", choices=("p2p", "nccl"), default="p2p")
    parser.add_argument("--generate", type=int, default=1)
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "engine/checkpoints")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--draft")
    weights.add_argument("--modelopt", metavar="CHECKPOINT_NAME")
    parser.add_argument("--tiled-top-k", action="store_true")
    parser.add_argument("--decode-partitioned", action="store_true")
    args = parser.parse_args()
    if args.generate < 1:
        parser.error("generate must be positive")
    if (args.compensated or args.partitioned) and args.chunk is None:
        parser.error("projection and attention variants require --chunk")
    if args.ids_file:
        ids = json.loads(args.ids_file.read_text())
    else:
        if not 1 <= args.length <= 32768:
            parser.error("length outside experiment range")
        ids = ([155, 284, 220, 17] * ((args.length + 3) // 4))[:args.length]
    if (not isinstance(ids, list) or not 1 <= len(ids) <= 32768 or
            any(type(token) is not int or token < 0 for token in ids)):
        parser.error("expected a list of 1–32768 nonnegative token IDs")
    checkpoints = args.checkpoints.resolve()
    checkpoint = args.modelopt or "Qwen3-8B"
    if (Path(checkpoint).name != checkpoint or checkpoint in (".", "..") or
            not (checkpoints / checkpoint).is_dir() or (checkpoints / checkpoint).is_symlink()):
        parser.error("expected a named model directory directly under --checkpoints")
    if args.modelopt and args.compensated:
        parser.error("ModelOpt TP2 uses W4A4 projections and cannot use --compensated")
    if args.draft and (Path(args.draft).name != args.draft or args.draft in (".", "..") or
                       not (checkpoints / args.draft).is_dir() or (checkpoints / args.draft).is_symlink()):
        parser.error("--draft expects a named model directory directly under --checkpoints")
    if args.tiled_top_k and not args.draft:
        parser.error("--tiled-top-k requires --draft")
    output = args.output.resolve()
    output.mkdir()
    ids = ",".join(map(str, ids))
    name = "m07-profile-" + uuid4().hex[:12]
    binary = "sm120-tp2-nccl" if args.transport == "nccl" else "sm120-tp2"
    with (ROOT / "engine/build" / binary).open("rb") as source:
        binary_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    command = [
        "podman", "run", "--rm", "--name", name, "--pull=never", "--network=none",
        "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--device", "nvidia.com/gpu=all", "--memory=35g", "--env", "OMP_NUM_THREADS=4",
        "--tmpfs", "/tmp:rw,exec,size=512m", "--env", "HOME=/tmp",
        "-v", f"{ROOT / 'engine'}:/src:ro,z", "-v", f"{output}:/results:rw,z",
        "-v", f"{checkpoints}:/checkpoints:ro",
        "--entrypoint", "/usr/local/bin/nsys", guard.IMAGE,
        "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
        "--output=/results/tp2", f"/src/build/{binary}",
        f"/checkpoints/{checkpoint}", "--modelopt" if args.modelopt else "--fused-projections", "--ids", ids,
        "--generate", str(args.generate), "--timings", "--collective", args.transport,
    ]
    if args.chunk is not None:
        command += ["--prefill-chunk", str(args.chunk)]
    if args.compensated:
        command.append("--prefill-bf16x2")
    if args.partitioned:
        command.append("--prefill-partitioned")
    if args.decode_partitioned:
        command.append("--decode-partitioned")
    if args.draft:
        command += ["--dflash2", f"/checkpoints/{args.draft}", "--verify-bf16x2"]
    if args.tiled_top_k:
        command.append("--dflash2-tiled-top-k")
    (output / "binary.json").write_text(json.dumps({"name": binary, "sha256": binary_sha256}) + "\n")
    return run_guarded(command, name, output / "manifest.json")


if __name__ == "__main__":
    sys.exit(main())
