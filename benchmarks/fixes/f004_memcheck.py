"""Run targeted full-graph invalid-route recovery under CUDA memcheck."""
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
    name = "f004-memcheck-" + uuid4().hex[:8]
    command = [
        "podman", "run", "--rm", "--name", name, "--network=none", "--pull=never",
        "--read-only", "--cap-drop=ALL", "--device", "nvidia.com/gpu=all",
        "-v", f"{binary.parent}:/binary:ro,z", "-v", f"{pack.parent}:/models:ro,z",
        "--entrypoint", "/usr/local/cuda/bin/compute-sanitizer", guard.IMAGE,
        "--tool", "memcheck", "--report-api-errors", "no", "--error-exitcode", "42",
        f"/binary/{binary.name}", f"/models/{pack.name}", "--quick",
    ]
    return run_guarded(command, name, args.manifest.resolve(), timeout_seconds=600)


if __name__ == "__main__":
    sys.exit(main())
