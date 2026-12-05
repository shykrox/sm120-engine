"""Run one experiment under the Mission 02 production guard and shared lock."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "mission-02"))
import run_gpu as guard

def main():
    name = f"m03-cuda-{uuid4().hex[:12]}"
    backend = [] if "--nvfp4" in sys.argv[1:] else ["--cuda"]
    args = ["podman", "run", "--rm", "--name", name, "--pull=never", "--network=none",
            "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--device", "nvidia.com/gpu=all", "--memory=42g", "--env", "OMP_NUM_THREADS=4",
            "-v", f"{ROOT / 'engine'}:/src:ro,z", "--entrypoint", "/src/build/sm120-cuda",
            guard.IMAGE, "/src/checkpoints/Qwen3-8B", *backend, *sys.argv[1:]]
    with (ROOT / "engine/build/sm120-cuda").open("rb") as binary:
        binary_sha = hashlib.file_digest(binary, "sha256").hexdigest()
    manifest = {"command": args, "binary_sha256": binary_sha, "git_head": guard.command("git", "rev-parse", "HEAD"), "samples": []}
    lock = os.open(guard.RESULTS, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        comfy = guard.command("systemctl", "show", "-p", "MainPID", "--value", "comfyui")
        for _ in range(3):
            state = guard.sample()
            manifest["samples"].append(state)
            issue = guard.safety_issue(state, comfy)
            if issue:
                raise RuntimeError(issue)
            time.sleep(0.35)
        stop_at = time.monotonic() + 180
        with subprocess.Popen(args) as child:
            try:
                while child.poll() is None:
                    state = guard.sample()
                    manifest["samples"].append(state)
                    issue = guard.safety_issue(state, comfy, name)
                    if issue or time.monotonic() >= stop_at:
                        raise RuntimeError(issue or "GPU run timed out")
                    time.sleep(0.35)
            finally:
                if child.poll() is None:
                    guard.remove_own_container(name)
                    child.terminate()
            manifest["returncode"] = child.returncode
            return child.returncode
    finally:
        manifest["container_removed"] = guard.remove_own_container(name)
        (ROOT / "engine" / "build" / "cuda-manifest.json").write_text(json.dumps(manifest, indent=2))
        os.close(lock)

if __name__ == "__main__":
    sys.exit(main())
