"""Guard the local SGLang offline engine with the Mission 02 GPU lock."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/mission-02"))
import run_gpu as guard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    spec, options = parser.parse_known_args()
    name = "m06-sglang-" + uuid4().hex[:12]
    command = [
        "podman", "run", "--rm", "--name", name, "--pull=never", "--network=none",
        "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--device", "nvidia.com/gpu=all", "--memory=35g", "--shm-size=1g",
        "--tmpfs", "/tmp:rw,exec,size=1g", "--env", "HOME=/tmp", "--env", "HF_HUB_OFFLINE=1",
        "--env", "TRANSFORMERS_OFFLINE=1", "--env", "OMP_NUM_THREADS=4",
        "-v", f"{ROOT / 'engine'}:/src:ro,z",
        "-v", f"{ROOT / 'benchmarks/mission-06'}:/scripts:ro,z",
        "--entrypoint", "/opt/sglang/bin/python", "8aeb1595ac55",
        "-B", "/scripts/offline_sglang.py", *options,
    ]
    return run_guarded(command, name, spec.manifest)


def run_guarded(command, name, manifest, timeout_seconds=240):
    record = {"command": command, "samples": [], "timeout_seconds": timeout_seconds, "git_head": guard.command("git", "rev-parse", "HEAD")}
    common_git_directory = Path(guard.command("git", "rev-parse", "--path-format=absolute", "--git-common-dir"))
    lock = os.open(common_git_directory.parent / "experiments/mission-02", os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        comfy = guard.command("systemctl", "show", "-p", "MainPID", "--value", "comfyui")
        for _ in range(3):
            state = guard.sample()
            record["samples"].append(state)
            issue = guard.safety_issue(state, comfy)
            if issue:
                raise RuntimeError(issue)
            time.sleep(0.35)
        deadline = time.monotonic() + timeout_seconds
        with subprocess.Popen(command) as child:
            try:
                while child.poll() is None:
                    state = guard.sample()
                    record["samples"].append(state)
                    issue = guard.safety_issue(state, comfy, name)
                    if issue or time.monotonic() > deadline:
                        raise RuntimeError(issue or "Guarded run timed out")
                    time.sleep(0.35)
            finally:
                if child.poll() is None:
                    guard.remove_own_container(name)
                    child.terminate()
            record["returncode"] = child.returncode
            return child.returncode
    finally:
        record["container_removed"] = guard.remove_own_container(name)
        manifest.write_text(json.dumps(record, indent=2) + "\n")
        os.close(lock)


if __name__ == "__main__":
    sys.exit(main())
