"""Profile one TP2 request under the shared production guard."""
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
    parser.add_argument("output", type=Path)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--chunk", type=int)
    args = parser.parse_args()
    if not 1 <= args.length <= 32768:
        parser.error("length outside experiment range")
    output = args.output.resolve()
    output.mkdir()
    ids = ",".join(map(str, ([155, 284, 220, 17] * ((args.length + 3) // 4))[:args.length]))
    name = "m07-profile-" + uuid4().hex[:12]
    command = [
        "podman", "run", "--rm", "--name", name, "--pull=never", "--network=none",
        "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--device", "nvidia.com/gpu=all", "--memory=35g", "--env", "OMP_NUM_THREADS=4",
        "--tmpfs", "/tmp:rw,exec,size=512m", "--env", "HOME=/tmp",
        "-v", f"{ROOT / 'engine'}:/src:ro,z", "-v", f"{output}:/results:rw,z",
        "--entrypoint", "/usr/local/bin/nsys", guard.IMAGE,
        "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
        "--output=/results/tp2", "/src/build/sm120-tp2",
        "/src/checkpoints/Qwen3-8B", "--fused-projections", "--ids", ids,
        "--generate", "1", "--timings",
    ]
    if args.chunk is not None:
        command += ["--prefill-chunk", str(args.chunk)]
    return run_guarded(command, name, output / "manifest.json")


if __name__ == "__main__":
    sys.exit(main())
