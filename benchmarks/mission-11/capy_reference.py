"""Generate a local CapyFlash TP2 reference inside an isolated network namespace."""
import argparse
from pathlib import Path
import sys
from uuid import uuid4

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mission-06"))
from run_sglang import run_guarded

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--dump", type=Path)
    parser.add_argument("--tokens", type=int, default=8)
    args = parser.parse_args()
    pack = args.pack.resolve(strict=True)
    name = "m11-capy-" + uuid4().hex[:8]
    image = "a5f802e6a598882819d7cf72d3ce69e69fb7724042f6ed6146ce256ab877719c"
    dump = []
    if args.dump:
        path = args.dump.resolve()
        path.mkdir()
        dump = ["-e", "NINFER_QWEN4_TFDUMP=/dump", "-v", f"{path}:/dump:rw,z"]
    raise SystemExit(run_guarded([
        "podman", "run", "--rm", "--name", name, "--network=none", "--pull=never",
        "--device", "nvidia.com/gpu=all",
        "-v", "/srv/ai/engines/capy-flash/v0.17.1:/opt/capy:ro,z",
        "-v", f"{pack.parent}:/models:ro,z", "-v", f"{HERE}:/fixtures:ro,z",
        *dump, "-e", "LD_LIBRARY_PATH=/opt/capy/lib", "--entrypoint", "/usr/bin/python3",
        image, "-B", "/fixtures/capy_client.py", f"/models/{pack.name}", args.prompt, str(args.tokens),
    ], name, args.manifest.resolve()))
