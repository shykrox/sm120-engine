"""Re-run the unchanged BF16 Qwen3 TP2 reference as a regression control."""
import argparse
from pathlib import Path
import sys
from uuid import uuid4

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mission-06"))
from run_sglang import guard, run_guarded

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    binary, checkpoint = args.binary.resolve(strict=True), args.checkpoint.resolve(strict=True)
    name = "m11-qwen3-control-" + uuid4().hex[:8]
    ids = ",".join(map(str, [155, 284, 220, 17] * 1024))
    raise SystemExit(run_guarded([
        "podman", "run", "--rm", "--name", name, "--network=none", "--pull=never",
        "--read-only", "--cap-drop=ALL", "--device", "nvidia.com/gpu=all",
        "-v", f"{binary.parent}:/binary:ro,z", "-v", f"{checkpoint}:/model:ro,z",
        "--entrypoint", f"/binary/{binary.name}", guard.IMAGE,
        "/model", "--collective", "nccl", "--fused-projections", "--prefill-chunk", "256",
        "--prefill-bf16x2", "--prefill-partitioned", "--decode-partitioned",
        "--ids", ids, "--generate", "32", "--logits",
    ], name, args.manifest.resolve()))
