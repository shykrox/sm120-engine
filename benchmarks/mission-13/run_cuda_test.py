"""Run a Qwen4 pack-based CUDA test under the shared production guard."""
import argparse
from pathlib import Path
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mission-06"))
from run_sglang import guard, run_guarded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    binary, pack = (path.resolve(strict=True) for path in (args.binary, args.pack))
    if args.manifest.exists():
        parser.error("manifest already exists")
    name = "m13-check-" + uuid4().hex[:8]
    return run_guarded([
        "podman", "run", "--rm", "--name", name, "--network=none", "--pull=never",
        "--read-only", "--cap-drop=ALL", "--device", "nvidia.com/gpu=all",
        "-v", f"{binary.parent}:/binary:ro,z", "-v", f"{pack.parent}:/models:ro,z",
        "--entrypoint", f"/binary/{binary.name}", guard.IMAGE, f"/models/{pack.name}",
    ], name, args.manifest.resolve(), timeout_seconds=120)


if __name__ == "__main__":
    sys.exit(main())
