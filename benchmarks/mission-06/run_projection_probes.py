"""Run compiled M06 projection probes or profile the native ModelOpt CLI."""
import argparse
from pathlib import Path
import sys
from uuid import uuid4

from run_sglang import ROOT, guard, run_guarded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("modelopt-probe", "fouroversix-probe", "nsys-modelopt"))
    parser.add_argument("engine", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(exist_ok=True)
    if args.mode == "fouroversix-probe" and not args.probe:
        parser.error("--probe is required for Four-over-Six")
    name = "m06-projection-" + uuid4().hex[:12]
    command = [
        "podman", "run", "--rm", "--name", name, "--pull=never", "--network=none",
        "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--device", "nvidia.com/gpu=all", "--memory=35g", "--env", "OMP_NUM_THREADS=4",
        "--tmpfs", "/tmp:rw,exec,size=512m", "--env", "HOME=/tmp",
        "-v", f"{args.engine.resolve()}:/src:ro,z",
        "-v", f"{out}:/results:rw,z",
    ]
    if args.mode == "modelopt-probe":
        entry, parameters = "/src/build/m06-modelopt-projection", ["/dev/shm/m06-projection-fixture"]
    elif args.mode == "fouroversix-probe":
        binary = args.probe.resolve(strict=True)
        command += ["-v", f"{binary}:/m06-fos-probe:ro,z"]
        entry, parameters = "/m06-fos-probe", []
    else:
        entry = "/usr/local/bin/nsys"
        parameters = [
            "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
            "--output=/results/modelopt-verified", "/src/build/sm120-cuda",
            "/src/checkpoints/Qwen3-8B-modelopt-p42",
            "--nvfp4", "--modelopt", "--packed", "/src/checkpoints/Qwen3-8B-modelopt-p42",
            "--ids", "155,284,220,17", "--generate", "4", "--timings",
        ]
    command += ["--entrypoint", entry, guard.IMAGE, *parameters]
    return run_guarded(command, name, out / f"{args.mode}-manifest.json")


if __name__ == "__main__":
    sys.exit(main())
