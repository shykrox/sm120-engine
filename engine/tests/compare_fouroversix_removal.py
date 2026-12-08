"""Compare Qwen4 CLI outputs from identical greedy runs, as IEEE FP32 bits."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--context", type=int, required=True)
    args = p.parse_args()
    a, b = (json.loads(path.read_text()) for path in (args.baseline, args.candidate))
    for key in ("token_ids", "generated_ids"):
        if a[key] != b[key]:
            at = next((i for i, (x, y) in enumerate(zip(a[key], b[key])) if x != y), min(len(a[key]), len(b[key])))
            raise SystemExit(f"{key} differs at index {at}")
    if len(a["token_ids"]) != args.context or len(a["generated_ids"]) != 32:
        raise SystemExit("unexpected context or generated token count")
    if len(a["last_logits"]) != 248320 or len(b["last_logits"]) != 248320:
        raise SystemExit("unexpected logits length")
    if any(not math.isfinite(value) for output in (a, b) for value in output["last_logits"]):
        raise SystemExit("non-finite logits cannot be compared from JSON faithfully")
    x, y = (struct.pack(f"<{len(o['last_logits'])}f", *o["last_logits"]) for o in (a, b))
    if x != y:
        i = next(i for i in range(len(x) // 4) if x[i*4:i*4+4] != y[i*4:i*4+4])
        raise SystemExit(f"last_logits differs at index {i}: {x[i*4:i*4+4].hex()} vs {y[i*4:i*4+4].hex()}")
    ids = struct.pack(f"<{len(a['token_ids'])}Q", *a["token_ids"])
    print(json.dumps({"context": args.context, "input_ids_sha256_le_u64": hashlib.sha256(ids).hexdigest(),
                      "generated_ids": a["generated_ids"], "last_logits_count": len(a["last_logits"]),
                      "last_logits_sha256_le_f32": hashlib.sha256(x).hexdigest(),
                      "last_logits_bitwise_equal": True}, indent=2))


if __name__ == "__main__":
    main()
