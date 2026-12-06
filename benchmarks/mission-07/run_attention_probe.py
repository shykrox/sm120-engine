"""Execute the built M07 FP32 attention smoke under the production guard."""
import argparse
from pathlib import Path
import sys
from uuid import uuid4

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/mission-06"))
from run_sglang import guard, run_guarded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    name = "m07-attention-" + uuid4().hex[:12]
    command = [
        "podman", "run", "--rm", "--name", name, "--pull=never", "--network=none",
        "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--device", "nvidia.com/gpu=all", "-v", f"{ROOT / 'engine'}:/src:ro,z",
        "--entrypoint", "/src/build/m07/m07-attention-test", guard.IMAGE,
    ]
    return run_guarded(command, name, args.manifest)


if __name__ == "__main__":
    sys.exit(main())
