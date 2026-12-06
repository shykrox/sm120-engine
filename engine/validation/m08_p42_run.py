"""Run prepared p42 witnesses on one GPU with the shared Mission 02 guard."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

from m08_p42 import ROOT, digest

sys.path.insert(0, str(ROOT / "benchmarks/mission-02"))
import run_gpu as guard


def run(options, manifest):
    root = Path(guard.command("git", "rev-parse", "--path-format=absolute", "--git-common-dir")).parent
    binary = options.prepared / "p42-repro"
    data = json.loads(options.cpu_report.read_text())
    manifest.update(image_id=guard.IMAGE, gpu=options.gpu, git_head=guard.command("git", "rev-parse", "HEAD"),
                    source_sha256=digest(ROOT / "engine/validation/m08_p42_repro.cu"), binary_sha256=digest(binary),
                    cpu_report_sha256=digest(options.cpu_report), services_before=guard.services(), runs=[], samples=[])
    lock = os.open(root / "experiments/mission-02", os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        comfy = guard.command("systemctl", "show", "-p", "MainPID", "--value", "comfyui")
        for _ in range(3):
            state = guard.sample()
            manifest["samples"].append(state)
            if issue := guard.safety_issue(state, comfy):
                raise RuntimeError(issue)
            time.sleep(0.35)
        for case in data["cases"]:
            execute_case(options, case, comfy, manifest)
        manifest["samples"].append(guard.sample())
    finally:
        os.close(lock)


def execute_case(options, case, comfy, manifest):
    for key, directory in (("operands", options.prepared), ("m07_bf16", options.prepared), ("pack", options.packed)):
        path = Path(case[key])
        if path.name != str(path) or digest(directory / path) != case[key + "_sha256"]:
            raise ValueError(f"replay input mismatch: {key}")
    name = f"m08-p42-{uuid4().hex[:12]}"
    args = ["podman", "run", "--name", name, "--rm", "--pull=never", "--network=none", "--read-only",
            "--cap-drop=ALL", "--security-opt=no-new-privileges", "--device", f"nvidia.com/gpu={options.gpu}",
            "-v", f"{options.prepared}:/work:ro,Z", "-v", f"{options.packed}:/packed:ro",
            "--entrypoint", "/work/p42-repro", guard.IMAGE, "/packed/" + case["pack"],
            "/work/" + case["operands"], "/work/" + case["m07_bf16"], str(case["cpu"]["row"])]
    record = {"case": case["case"], "command": args, "samples": []}
    manifest["runs"].append(record)
    deadline = time.monotonic() + 15
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as child:
        try:
            while child.poll() is None:
                state = guard.sample()
                record["samples"].append(state)
                issue = guard.safety_issue(state, comfy, name)
                if issue or time.monotonic() >= deadline:
                    raise RuntimeError(issue or "focused GPU run exceeded 15 seconds")
                time.sleep(0.25)
        finally:
            record["container_removed"] = guard.remove_own_container(name)
            if child.poll() is None:
                child.terminate()
            stdout, stderr = child.communicate(timeout=8)
            record.update(stdout=stdout, stderr=stderr, returncode=child.returncode)
    if child.returncode != 0 or not record["container_removed"]:
        raise RuntimeError(f"GPU trial failed: {case['case']}")
    record["result"] = json.loads(stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "packed", "cpu_report", "manifest"):
        parser.add_argument(name, type=lambda s: Path(s).resolve())
    parser.add_argument("--gpu", choices=(0, 1), type=int, default=1)
    options = parser.parse_args()
    manifest = {}
    with options.manifest.open("x") as output:
        try:
            run(options, manifest)
            manifest["status"] = "ran"
        except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
            manifest.update(status="error", issue=str(error))
            print(error, file=sys.stderr)
        finally:
            manifest["services_after"] = guard.services()
            print(json.dumps(manifest, indent=2, allow_nan=False), file=output)
    return int(manifest["status"] != "ran")


if __name__ == "__main__":
    sys.exit(main())
