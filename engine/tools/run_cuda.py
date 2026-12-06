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
    modes.add_argument("--tp2-modelopt", metavar="CHECKPOINT_NAME")
    parser.add_argument("--manifest", type=Path, default=ROOT / "engine/build/cuda-manifest.json")
    parser.add_argument("--checkpoint-root", "--checkpoints", type=Path, default=ROOT / "engine/checkpoints")
    options, forward = parser.parse_known_args()
    if "--cuda-head" in forward and (not options.modelopt or "--fp32-head" in forward):
        parser.error("--cuda-head requires --modelopt and conflicts with --fp32-head")
    tp2_modelopt = options.tp2_modelopt is not None
    modelopt_checkpoint = options.tp2_modelopt if tp2_modelopt else options.modelopt
    if "--fouroversix" in forward and (modelopt_checkpoint is not None or options.resident or options.tp2 or
                                      options.tp2_nccl or "--nvfp4" not in forward):
        parser.error("--fouroversix requires the dynamic --nvfp4 backend")
    checkpoint_root = options.checkpoint_root.resolve()
    if not checkpoint_root.is_dir():
        parser.error("--checkpoint-root must be a directory")
    if "--dflash2" in forward:
        position = forward.index("--dflash2")
        if (not (options.tp2 or options.tp2_nccl) or forward.count("--dflash2") != 1 or
                position + 1 >= len(forward)):
            parser.error("--dflash2 requires TP2 and one draft directory under /src/checkpoints")
        draft = Path(forward[position + 1])
        if (draft.parent != Path("/src/checkpoints") or draft.name in ("", ".", "..") or
                (checkpoint_root / draft.name).is_symlink() or not (checkpoint_root / draft.name).is_dir()):
            parser.error("--dflash2 requires a named draft directory directly under /src/checkpoints")
    pack_verification = None
    checkpoint = "/src/checkpoints/Qwen3-8B"
    if modelopt_checkpoint is not None:
        name_path = Path(modelopt_checkpoint)
        if (name_path.name != modelopt_checkpoint or name_path.name in ("", ".", "..") or
                {"--packed", "--nvfp4", "--cuda"}.intersection(forward)):
            mode = "--tp2-modelopt" if tp2_modelopt else "--modelopt"
            parser.error(f"{mode} requires one compiled checkpoint name and selects the backend")
        path = checkpoint_root / name_path
        if path.is_symlink():
            parser.error("ModelOpt checkpoint directory must not be a symlink")
        pack_verification = json.loads(subprocess.check_output([
            sys.executable, "-B", str(ROOT / "engine/compiler/m06_modelopt.py"), "--verify", str(path)
        ], text=True))
        checkpoint = f"/src/checkpoints/{modelopt_checkpoint}"
        forward = (["--modelopt", *forward] if tp2_modelopt else
                   ["--nvfp4", "--modelopt", "--packed", checkpoint, *forward])
    elif "--packed" in forward:
        position = forward.index("--packed")
        if options.resident or options.tp2 or options.tp2_nccl or "--nvfp4" not in forward or position + 1 >= len(forward):
            parser.error("--packed requires --nvfp4 and a directory under /src/checkpoints")
        relative = Path(forward[position + 1])
        if relative.parent != Path("/src/checkpoints") or relative.name in ("", ".", ".."):
            parser.error("Use a named directory directly under /src/checkpoints")
        path = checkpoint_root / relative.name
        if path.is_symlink():
            parser.error("Packed directory must not be a symlink")
        pack_verification = json.loads(subprocess.check_output([
            sys.executable, "-B", str(ROOT / "engine/compiler/packed_manifest.py"), str(path)
        ], text=True))
    binary_name = "sm120-cuda"
    if options.resident:
        binary_name = "sm120-resident"
    elif options.tp2:
        binary_name = "sm120-tp2"
    elif options.tp2_nccl:
        binary_name = "sm120-tp2-nccl"
    elif tp2_modelopt:
        nccl = any(flag == "--collective" and value == "nccl" for flag, value in zip(forward, forward[1:]))
        binary_name = "sm120-tp2-nccl" if nccl else "sm120-tp2"
    backend = ["--cuda"] if binary_name == "sm120-cuda" and "--nvfp4" not in forward else []
    checkpoint_mount = []
    if checkpoint_root != (ROOT / "engine/checkpoints").resolve():
        checkpoint_mount = ["-v", f"{checkpoint_root}:/checkpoints:ro"]
        checkpoint = '/checkpoints/' + Path(checkpoint).name
        for flag in ('--packed', '--dflash2'):
            if flag in forward:
                value = forward.index(flag) + 1
                forward[value] = '/checkpoints/' + Path(forward[value]).name
    args = ["podman", "run", "--rm", "--name", name, "--pull=never", "--network=none",
            "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--device", "nvidia.com/gpu=all", "--memory=42g", "--env", "OMP_NUM_THREADS=4",
            "-v", f"{ROOT / 'engine'}:/src:ro,z", *checkpoint_mount, "--entrypoint", f"/src/build/{binary_name}",
            guard.IMAGE, checkpoint, *backend, *forward]
    with (ROOT / "engine/build" / binary_name).open("rb") as binary:
        binary_sha = hashlib.file_digest(binary, "sha256").hexdigest()
    manifest = {"command": args, "binary_sha256": binary_sha, "git_head": guard.command("git", "rev-parse", "HEAD"), "samples": [],
                "packed_verification": pack_verification}
    if tp2_modelopt:
        manifest["runtime_head"] = "bf16-fp32-cuda"
        manifest["projection"] = "modelopt-nvfp4-tp2"
    elif options.modelopt:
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
