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
    parser.add_argument("--test-arg", action="append", default=[], help="append an argument after the pack path")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--memcheck", action="store_true", help="run under Compute Sanitizer")
    parser.add_argument("--no-trace", action="store_true", help="exercise the ordinary device chain without residual diagnostics")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    binary, pack = (path.resolve(strict=True) for path in (args.binary, args.pack))
    if args.manifest.exists():
        parser.error("manifest already exists")
    name = "m13-check-" + uuid4().hex[:8]
    command = [
        "podman", "run", "--rm", "--name", name, "--network=none", "--pull=never",
        "--read-only", "--cap-drop=ALL", "--device", "nvidia.com/gpu=all",
        "-v", f"{binary.parent}:/binary:ro,z", "-v", f"{pack.parent}:/models:ro,z",
    ]
    command += ["--env", "SM120_F023D9B4_OWNED=1"]
    command += ["--env", "SM120_F023D9B5_SCRATCH=1"]
    command += ["--env", "SM120_F023D9B5_POOL=1"]
    command += ["--env", "SM120_F023D9C_GDN=1"]
    command += ["--env", "SM120_F023D9C_QSA=1"]
    command += ["--env", "SM120_F023D9C_CHAIN=1", "--env", "SM120_F023D9D_GPU_MERGE=1", "--env", "SM120_F023D9D_RESIDENT_HEAD=1"]
    if not args.no_trace:
        command += ["--env", "SM120_F023D9C_TRACE=1"]
    if args.memcheck:
        command += ["--entrypoint", "/usr/local/cuda/bin/compute-sanitizer", guard.IMAGE,
                    "--tool", "memcheck", "--report-api-errors", "no", "--error-exitcode", "42",
                    f"/binary/{binary.name}"]
    else:
        command += ["--entrypoint", f"/binary/{binary.name}", guard.IMAGE]
    command += [f"/models/{pack.name}", *args.test_arg]
    return run_guarded(command, name, args.manifest.resolve(), timeout_seconds=args.timeout)


if __name__ == "__main__":
    sys.exit(main())
