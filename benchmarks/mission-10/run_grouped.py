"""Measure CUDA event time for the unmodified CUTLASS SM120 79d fixture."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/mission-06"))
from run_sglang import guard, run_guarded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    binary, output = args.binary.resolve(), args.output.resolve()
    output.mkdir()
    for stage, n, k in [("gate", 512, 2048), ("down", 2048, 512)]:
        for m in [1, 16, 128]:
            for trial in range(1, 4):
                label = f"{stage}-m{m}-r{trial}"
                name = f"m10-grouped-{label}"
                code = run_guarded([
                    "podman", "run", "--rm", "--name", name, "--network=none",
                    "--pull=never", "--read-only", "--cap-drop=ALL",
                    "--device", "nvidia.com/gpu=all", "-v", f"{binary.parent}:/results:ro,z",
                    "--entrypoint", f"/results/{binary.name}", guard.IMAGE,
                    f"--m={m}", f"--n={n}", f"--k={k}", "--groups=8",
                    "--alpha=1", "--beta=0", "--iterations=50",
                ], name, output / f"{label}.manifest.json")
                print(label, code, flush=True)
                if code:
                    return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
