"""Reproduce the native Feyd89 expert probe under the shared GPU guard."""

import argparse
import hashlib
import json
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
    parser.add_argument("--device", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    pack = args.pack.resolve(strict=True)
    manifest = args.manifest.resolve()
    if manifest.exists():
        parser.error("manifest already exists")
    name = "m13-moe-" + uuid4().hex[:8]
    command = [
        "podman", "run", "--rm", "--name", name, "--network=none", "--pull=never",
        "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--device", "nvidia.com/gpu=all", "-v", f"{binary.parent}:/binary:ro,z",
        "-v", f"{pack.parent}:/models:ro,z", "--entrypoint", f"/binary/{binary.name}",
        guard.IMAGE, f"/models/{pack.name}", str(args.device),
    ]
    try:
        return run_guarded(command, name, manifest, timeout_seconds=30)
    finally:
        if manifest.is_file():
            record = json.loads(manifest.read_text())
            record["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
            manifest.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
