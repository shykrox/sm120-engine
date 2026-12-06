"""Profile a short Qwen4 generation using the shared production GPU guard."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mission-06"))
from run_sglang import guard, run_guarded

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--context", type=int, default=10)
    parser.add_argument("--ids", help="comma-separated forced input IDs")
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--mode", default="generate-dual-ops")
    parser.add_argument("--prefill-chunk", type=int, default=1, metavar="N")
    parser.add_argument("--placement-index", type=Path, help="verified F011 JSONL placement index")
    parser.add_argument("--events", action="store_true")
    parser.add_argument("--nsys", action="store_true")
    parser.add_argument("--graph-nodes", action="store_true", help="trace each CUDA Graph node with Nsight")
    args = parser.parse_args()
    if args.timeout <= 0 or args.context <= 0 or args.tokens < 0:
        parser.error("timeout and context must be positive and tokens nonnegative")
    if not 1 <= args.prefill_chunk <= 64:
        parser.error("prefill chunk must be between 1 and 64")
    if args.ids:
        ids = [int(value) for value in args.ids.split(",")]
    else:
        pattern = [2229, 5631, 1725, 56485, 13, 1900, 5631, 1725, 56485, 13]
        ids = [pattern[i % len(pattern)] for i in range(args.context)]

    if args.graph_nodes and not args.nsys:
        parser.error("--graph-nodes requires --nsys")
    binary, pack, output = args.binary.resolve(strict=True), args.pack.resolve(strict=True), args.output.resolve()
    output.mkdir()
    name = "m12-profile-" + uuid4().hex[:8]
    entrypoint = "/usr/local/bin/nsys" if args.nsys else "/binary/" + binary.name
    options = [
        "profile", "--trace=cuda,nvtx,osrt", "--sample=none", "--cpuctxsw=none",
        *(["--cuda-graph-trace=node"] if args.graph_nodes else []),
        "--export=sqlite", "--stats=false", "--output=/results/critical",
        "/binary/" + binary.name,
    ] if args.nsys else []
    index = args.placement_index.resolve(strict=True) if args.placement_index else None
    manifest = output / "manifest.json"
    binary_sha256 = hashlib.sha256(binary.read_bytes()).hexdigest()
    status = run_guarded([
        "podman", "run", "--rm", "--name", name, "--network=none", "--pull=never",
        "--read-only", "--cap-drop=ALL", "--device", "nvidia.com/gpu=all",
        "-v", f"{binary.parent}:/binary:ro,z", "-v", f"{pack.parent}:/models:ro,z",
        "-v", f"{output}:/results:rw,z",
        *(["-v", f"{index}:/placement-index:ro,z", "-e", "SM120_F012_INDEX=/placement-index"] if index else []),
        *(["-e", "SM120_QWEN4_EVENTS=1"] if args.events else []),
        "--entrypoint", entrypoint, guard.IMAGE, *options,
        args.mode, f"/models/{pack.name}", str(args.tokens),
        *(["--prefill-chunk", str(args.prefill_chunk)] if args.prefill_chunk > 1 else []),
        *map(str, ids),
    ], name, manifest, timeout_seconds=args.timeout)
    record = json.loads(manifest.read_text())
    record["binary_sha256"] = binary_sha256
    manifest.write_text(json.dumps(record, indent=2) + "\n")
    raise SystemExit(status)
