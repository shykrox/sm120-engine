"""Check the real Qwen3 TP2 parallel verifier against its sequential execution."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--draft-trace", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir()
    short = [155, 284, 220, 17]
    cases = [("complete", short, [15, 15, 15], 3, 0),
             ("partial", short, [15, 15, 99], 2, 0),
             ("rejected", short, [99, 15], 0, 0)]
    for size in (2, 4, 8, 16):
        cases.append((f"m{size}", short, [15] * size, None, 0))
    arc = json.loads((ROOT / "engine/build/m06/arc-validation-ids.json").read_text())
    eos_case, = [case for case in arc["cases"] if case["id"] == "Mercury_7207620"]
    cases.append(("eos", eos_case["input_ids"], [98848, 25, 362, 151645, 99], 4, 151645))
    if args.draft_trace:
        draft = json.loads(args.draft_trace.read_text())
        cases.append(("dflash2-replay", draft["input_ids"], draft["proposal_ids"], None, 0))
    records = {}
    runner = ROOT / "engine/tools/run_cuda.py"
    for name, ids, proposals, accepts, eos in cases:
        target = output / f"{name}.json"
        with target.open("x") as stream:
            subprocess.run([
                sys.executable, "-B", str(runner), "--tp2", "--fused-projections",
                "--manifest", str(output / f"{name}-manifest.json"),
                "--ids", ",".join(map(str, ids)), "--verify-ids", ",".join(map(str, proposals)),
                "--verify-sequential", "--timings",
            ], check=True, stdout=stream, cwd=ROOT)
        record = json.loads(target.read_text())
        verified = record["speculative_verification"]
        if verified.get("sequential_oracle") != "passed":
            raise ValueError(f"{name}: missing sequential verification")
        count = verified["accepted_proposals"]
        if (accepts is not None and count != accepts) or verified["logical_rollback_position"] != len(ids) + count:
            raise ValueError(f"{name}: incorrect accepted length or KV rollback")
        if eos and record["generated_ids"][-1] != eos:
            raise ValueError(f"{name}: EOS did not terminate emissions")
        records[name] = record
    print(json.dumps(records, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
