"""Profile a short Qwen4 generation using the shared production GPU guard."""
import argparse
from pathlib import Path
import sys
from uuid import uuid4

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mission-06"))
from run_sglang import guard, run_guarded

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--mode", default="generate-dual-ops")
    parser.add_argument("--nsys", action="store_true")
    args = parser.parse_args()
    binary, pack, output = args.binary.resolve(strict=True), args.pack.resolve(strict=True), args.output.resolve()
    output.mkdir()
    name = "m12-profile-" + uuid4().hex[:8]
    entrypoint = "/usr/local/bin/nsys" if args.nsys else "/binary/" + binary.name
    options = [
        "profile", "--trace=cuda,nvtx,osrt", "--sample=none", "--cpuctxsw=none",
        "--export=sqlite", "--stats=false", "--output=/results/critical",
        "/binary/" + binary.name,
    ] if args.nsys else []
    raise SystemExit(run_guarded([
        "podman", "run", "--rm", "--name", name, "--network=none", "--pull=never",
        "--read-only", "--cap-drop=ALL", "--device", "nvidia.com/gpu=all",
        "-v", f"{binary.parent}:/binary:ro,z", "-v", f"{pack.parent}:/models:ro,z",
        "-v", f"{output}:/results:rw,z",
        "--entrypoint", entrypoint, guard.IMAGE, *options,
        args.mode, f"/models/{pack.name}", str(args.tokens),
        "2229", "5631", "1725", "56485", "13", "1900", "5631", "1725", "56485", "13",
    ], name, output / "manifest.json"))
