"""Run the common Feyd89 Q6 head on two draft traces under the shared GPU guard."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from uuid import uuid4

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mission-06"))
from run_sglang import guard, run_guarded

SLOTS = 7
HIDDEN = 2048
VOCABULARY = 248320
LOGIT_FILES = ("basalt_logits.f32", "sm120_logits.f32")


def input_file(path):
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"expected a regular file: {resolved}")
    return resolved


def new_path(path):
    if path.exists() or path.is_symlink():
        raise ValueError(f"path already exists: {path}")
    resolved = path.parent.resolve(strict=True) / path.name
    if not resolved.parent.is_dir():
        raise ValueError(f"parent is not a directory: {resolved.parent}")
    return resolved


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish_results(staged, output):
    metrics = json.loads((staged / "metrics.json").read_bytes())
    if metrics["shape"] != [SLOTS, VOCABULARY] or len(metrics["rows"]) != SLOTS:
        raise ValueError("unexpected Q6 metrics shape")
    expected_bytes = SLOTS * VOCABULARY * 4
    for name in LOGIT_FILES:
        if (staged / name).stat().st_size != expected_bytes:
            raise ValueError(f"unexpected Q6 logit size: {name}")
    output.mkdir(mode=0o700)
    for name in (*LOGIT_FILES, "metrics.json"):
        with (staged / name).open("rb") as source, (output / name).open("xb") as destination:
            shutil.copyfileobj(source, destination)
    return {name: sha256(output / name) for name in (*LOGIT_FILES, "metrics.json")}


def execute(args):
    binary, target, basalt_norm, sm120_norm = (
        input_file(path) for path in (args.binary, args.target, args.basalt_norm, args.sm120_norm)
    )
    output, manifest = new_path(args.output), new_path(args.manifest)
    if args.timeout <= 0 or output == manifest:
        raise ValueError("timeout must be positive and output and manifest paths must differ")
    for path in (basalt_norm, sm120_norm):
        if path.stat().st_size != SLOTS * HIDDEN * 2:
            raise ValueError(f"expected {SLOTS} x {HIDDEN} BF16 values in {path}")

    name = "f023c1b-head-" + uuid4().hex[:12]
    provenance = {
        "target": str(target),
        "sha256": {kind: sha256(path) for kind, path in (
            ("binary", binary), ("basalt_norm", basalt_norm), ("sm120_norm", sm120_norm)
        )},
        "output": str(output),
    }
    with tempfile.TemporaryDirectory(prefix=f"{name}.", dir="/dev/shm") as temp:
        root = Path(temp)
        work = root / "work"
        work.mkdir(mode=0o700)
        guard_manifest = root / "guard.json"
        command = [
            "podman", "run", "--rm", "--name", name, "--pull=never", "--network=none", "--read-only",
            "--cap-drop=ALL", "--security-opt=no-new-privileges", "--security-opt=label=disable",
            "--device", "nvidia.com/gpu=0", "--device", "nvidia.com/gpu=1",
            "--volume", f"{binary}:/head:ro", "--volume", f"{target.parent}:/target:ro",
            "--volume", f"{basalt_norm}:/basalt.bf16:ro", "--volume", f"{sm120_norm}:/sm120.bf16:ro",
            "--volume", f"{work}:/work:rw", "--entrypoint", "/head", guard.IMAGE,
            f"/target/{target.name}", "/basalt.bf16", "/sm120.bf16", "/work/results",
        ]
        try:
            status = run_guarded(command, name, guard_manifest, timeout_seconds=args.timeout)
            if status == 0:
                provenance["output_sha256"] = publish_results(work / "results", output)
            return status
        finally:
            if guard_manifest.is_file():
                record = json.loads(guard_manifest.read_text())
                record.update(provenance)
                with manifest.open("x") as stream:
                    json.dump(record, stream, indent=2)
                    stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "target", "basalt_norm", "sm120_norm", "output", "manifest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--timeout", type=int, default=120)
    try:
        return execute(parser.parse_args())
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
