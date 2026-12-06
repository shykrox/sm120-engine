"""Run full Qwen4 generation with a resident CUDA vocabulary head."""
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
    parser.add_argument("manifest", type=Path)
    parser.add_argument("ids", type=int, nargs="+")
    parser.add_argument("--tokens", type=int, default=8)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--recurrence", action="store_true")
    modes.add_argument("--routed-experts", action="store_true")
    parser.add_argument("--device", type=int, choices=[0, 1])
    args = parser.parse_args()
    binary, pack = args.binary.resolve(strict=True), args.pack.resolve(strict=True)
    name = "m11-hybrid-" + uuid4().hex[:8]
    if (args.recurrence or args.routed_experts) and args.device is not None:
        parser.error("this mode uses both GPUs")
    mode = ["generate-gpu-head"] if args.device is not None else [
        "generate-dual-ops" if args.routed_experts else
        "generate-dual-gdn" if args.recurrence else "generate-dual-head"
    ]
    device = [] if args.device is None else [str(args.device)]
    raise SystemExit(run_guarded([
        "podman", "run", "--rm", "--name", name, "--network=none", "--pull=never",
        "--read-only", "--cap-drop=ALL", "--device", "nvidia.com/gpu=all",
        "-v", f"{binary.parent}:/binary:ro,z", "-v", f"{pack.parent}:/models:ro,z",
        "--entrypoint", f"/binary/{binary.name}", guard.IMAGE,
        *mode, f"/models/{pack.name}", *device, str(args.tokens), *map(str, args.ids),
    ], name, args.manifest.resolve()))
