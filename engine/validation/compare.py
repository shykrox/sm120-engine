"""Compare complete prefill and decode logits against an external oracle."""
import json
import math
import sys

def compare(a, b):
    if not a or len(a) != len(b):
        raise SystemExit("logit dimensions differ")
    d = [abs(x-y) for x,y in zip(a,b)]
    def top(scores):
        return set(sorted(range(len(scores)), key=scores.__getitem__)[-10:])
    return {"max_abs": max(d), "rms": math.sqrt(sum(x*x for x in d)/len(d)),
            "logits": len(d), "top10_overlap": len(top(a) & top(b))}

with open(sys.argv[1]) as f:
    run = json.load(f)
with open(sys.argv[2]) as f:
    ref = json.load(f)
prefill = compare(run["prefill_logits"], ref["prefill_logits"])
decode_a, decode_b = run["decode_logits"], ref["decode_logits"]
for data in (run, ref):
    ids = data["generated_ids"]
    steps = [data["prefill_logits"], *data["decode_logits"]]
    if not ids or len(steps) != len(ids):
        raise SystemExit("missing logits for generated tokens")
    for step, token in zip(steps, ids):
        if len(step) != prefill["logits"] or token != max(range(len(step)), key=step.__getitem__):
            raise SystemExit("trace does not match greedy generation")
if len(decode_a) != len(decode_b):
    raise SystemExit("decode trace lengths differ")
decode = [compare(a, b) for a,b in zip(decode_a, decode_b)]
report = {"prefill": prefill, "decode": decode, "generated_ids": run["generated_ids"],
          "reference_ids": ref["generated_ids"]}
print(json.dumps(report, indent=2))
if not (all(r["max_abs"] <= 0.02 and r["rms"] <= 0.002 and r["top10_overlap"] == 10
            for r in [prefill, *decode]) and run["generated_ids"] == ref["generated_ids"]):
    raise SystemExit(1)
