"""Build and measure synthetic TP2 recurrent-state copies on SM120."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/mission-06"))
from run_sglang import guard, run_guarded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output.resolve()
    output.mkdir()
    subprocess.run([
        "podman", "run", "--rm", "--network=none", "--pull=never", "--read-only",
        "-v", f"{ROOT / 'benchmarks/mission-10'}:/source:ro,z",
        "-v", f"{output}:/results:rw,z",
        "--entrypoint", "nvcc", guard.IMAGE, "-std=c++20", "-O3", "-arch=sm_120",
        "/source/snapshot.cu", "-o", "/results/snapshot",
    ], check=True, stdout=sys.stderr)
    name = "m10-snapshot-" + output.name
    return run_guarded([
        "podman", "run", "--rm", "--name", name, "--network=none",
        "--pull=never", "--read-only", "--cap-drop=ALL",
        "--device", "nvidia.com/gpu=all", "-v", f"{output}:/results:ro,z",
        "--entrypoint", "/results/snapshot", guard.IMAGE,
    ], name, output / "snapshot-manifest.json")


if __name__ == "__main__":
    sys.exit(main())
