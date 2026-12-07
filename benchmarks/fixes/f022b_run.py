"""Run the experimental F022B CLI under the existing production GPU guard."""
import argparse
from pathlib import Path
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mission-06"))
from run_sglang import guard, run_guarded

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("binary", type=Path)
p.add_argument("pack", type=Path)
p.add_argument("manifest", type=Path)
p.add_argument("tokens", type=int)
p.add_argument("ids", type=int, nargs="+")
p.add_argument("--timeout", type=int, default=1200)
a = p.parse_args()
if a.tokens <= 0 or a.timeout <= 0 or a.manifest.exists():
    p.error("tokens and timeout must be positive and manifest must not exist")
binary, pack = a.binary.resolve(strict=True), a.pack.resolve(strict=True)
name = "f022b-mtp-" + uuid4().hex[:8]
raise SystemExit(run_guarded([
    "podman", "run", "--rm", "--name", name, "--network=none", "--pull=never",
    "--read-only", "--cap-drop=ALL", "--device", "nvidia.com/gpu=all",
    "-v", f"{binary.parent}:/binary:ro,z", "-v", f"{pack.parent}:/models:ro,z",
    "--entrypoint", f"/binary/{binary.name}", guard.IMAGE,
    "generate-f022b-mtp", f"/models/{pack.name}", str(a.tokens), *map(str, a.ids),
], name, a.manifest.resolve(), timeout_seconds=a.timeout))
