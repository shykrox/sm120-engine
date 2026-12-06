"""Build and run the Qwen4-shaped routing fixture under the shared GPU lock."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/mission-06"))
from run_sglang import guard, run_guarded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir()
    bind = f"{output}:/results:rw,z"
    subprocess.run([
        "podman", "run", "--rm", "--network=none", "--pull=never", "--read-only",
        "-v", f"{ROOT / 'engine/moe'}:/source:ro,z", "-v", bind,
        "--entrypoint", "nvcc", guard.IMAGE, "-O3", "-std=c++20", "-arch=sm_120",
        "/source/route_test.cu", "-o", "/results/router",
    ], check=True, stdout=sys.stderr)
    with (output / "router").open("rb") as binary:
        (output / "binary.sha256").write_text(hashlib.file_digest(binary, "sha256").hexdigest() + "\n")
    name = "m09-route-" + output.name
    return run_guarded([
        "podman", "run", "--rm", "--name", name, "--network=none", "--pull=never",
        "--read-only", "--cap-drop=ALL", "--device", "nvidia.com/gpu=all",
        "-v", f"{output}:/results:ro,z", "--entrypoint", "/results/router", guard.IMAGE,
    ], name, output / "manifest.json")


if __name__ == "__main__":
    sys.exit(main())
