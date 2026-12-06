"""Run one experiment under the Mission 02 production guard and shared lock."""
import argparse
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
    parser = argparse.ArgumentParser(add_help=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--resident", action="store_true")
    modes.add_argument("--tp2", action="store_true")
    modes.add_argument("--tp2-nccl", action="store_true")
    modes.add_argument("--modelopt", metavar="CHECKPOINT_NAME")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "engine/checkpoints")
    parser.add_argument("--manifest", type=Path, default=ROOT / "engine/build/cuda-manifest.json")
    options, forward = parser.parse_known_args()
    if "--cuda-head" in forward and (not options.modelopt or "--fp32-head" in forward):
        parser.error("--cuda-head requires --modelopt and conflicts with --fp32-head")
    if "--fouroversix" in forward and (options.modelopt or options.resident or options.tp2 or
                                      options.tp2_nccl or "--nvfp4" not in forward):
        parser.error("--fouroversix requires the dynamic --nvfp4 backend")
    pack_verification = None
    checkpoints = options.checkpoints.resolve(strict=True)
    external_checkpoints = options.checkpoints != ROOT / "engine/checkpoints"
    checkpoint_mount = "/mnt" if external_checkpoints else "/src/checkpoints"
    checkpoint = f"{checkpoint_mount}/Qwen3-8B"
    if options.modelopt:
        name_path = Path(options.modelopt)
        if (name_path.name != options.modelopt or name_path.name in ("", ".", "..") or
                {"--packed", "--nvfp4", "--cuda"}.intersection(forward)):
            parser.error("--modelopt requires one compiled checkpoint name and selects the backend")
        path = checkpoints / name_path
        if path.is_symlink():
            parser.error("ModelOpt checkpoint directory must not be a symlink")
        pack_verification = json.loads(subprocess.check_output([
            sys.executable, "-B", str(ROOT / "engine/compiler/m06_modelopt.py"), "--verify", str(path)
        ], text=True))
        checkpoint = f"{checkpoint_mount}/{options.modelopt}"
        forward = ["--nvfp4", "--modelopt", "--packed", checkpoint, *forward]
    elif "--packed" in forward:
        position = forward.index("--packed")
        if options.resident or options.tp2 or options.tp2_nccl or "--nvfp4" not in forward or position + 1 >= len(forward):
            parser.error("--packed requires --nvfp4 and a directory under /src/checkpoints")
        relative = Path(forward[position + 1])
        if relative.parent != Path("/src/checkpoints") or relative.name in ("", ".", ".."):
            parser.error("Use a named directory directly under /src/checkpoints")
        path = checkpoints / relative.name
        if path.is_symlink():
            parser.error("Packed directory must not be a symlink")
        pack_verification = json.loads(subprocess.check_output([
            sys.executable, "-B", str(ROOT / "engine/compiler/packed_manifest.py"), str(path)
        ], text=True))
        forward[position + 1] = f"{checkpoint_mount}/{relative.name}"
    binary_name = "sm120-cuda"
    if options.resident:
        binary_name = "sm120-resident"
    elif options.tp2:
        binary_name = "sm120-tp2"
    elif options.tp2_nccl:
        binary_name = "sm120-tp2-nccl"
    backend = ["--cuda"] if binary_name == "sm120-cuda" and "--nvfp4" not in forward else []
    args = ["podman", "run", "--rm", "--name", name, "--pull=never", "--network=none",
            "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--device", "nvidia.com/gpu=all", "--memory=42g", "--env", "OMP_NUM_THREADS=4",
            "-v", f"{ROOT / 'engine'}:/src:ro,z",
            *(['-v', f'{checkpoints}:{checkpoint_mount}:ro,z'] if external_checkpoints else []),
            "--entrypoint", f"/src/build/{binary_name}",
            guard.IMAGE, checkpoint, *backend, *forward]
    with (ROOT / "engine/build" / binary_name).open("rb") as binary:
        binary_sha = hashlib.file_digest(binary, "sha256").hexdigest()
    manifest = {"command": args, "binary_sha256": binary_sha, "git_head": guard.command("git", "rev-parse", "HEAD"), "samples": [],
                "packed_verification": pack_verification}
    if options.modelopt:
        manifest["runtime_head"] = "bf16-fp32-cuda" if "--cuda-head" in forward else "bf16-fp32-reference"
    # All linked worktrees contend for the same lock as the primary checkout.
    common_git_directory = Path(guard.command("git", "rev-parse", "--path-format=absolute", "--git-common-dir"))
    lock = os.open(common_git_directory.parent / "experiments/mission-02", os.O_RDONLY)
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
        options.manifest.write_text(json.dumps(manifest, indent=2))
        os.close(lock)

if __name__ == "__main__":
    sys.exit(main())
