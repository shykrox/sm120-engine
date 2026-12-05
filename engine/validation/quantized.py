"""Measure drift at a common prompt and after greedy steps with a common prefix."""
import json
import math
import sys

def load(path):
    with open(path) as stream:
        return json.load(stream)

def logsoftmax(x):
    m = max(x)
    z = math.log(math.fsum(math.exp(v-m) for v in x))
    return [v-m-z for v in x]

def compare(trial, oracle):
    if not trial or len(trial) != len(oracle):
        raise ValueError("Logit shapes must agree")
    if not all(map(math.isfinite, trial + oracle)):
        raise ValueError("Invalid logit")
    error = [x-y for x, y in zip(trial, oracle)]
    p, q = logsoftmax(oracle), logsoftmax(trial)
    top = lambda x: set(sorted(range(len(x)), key=x.__getitem__)[-10:])
    return {"max_abs": max(map(abs, error)),
            "rms": math.sqrt(math.fsum(x*x for x in error) / len(error)),
            "kl_reference_candidate": math.fsum(math.exp(x)*(x-y) for x,y in zip(p,q)),
            "top10_overlap": len(top(trial) & top(oracle))}

trial, oracle = map(load, sys.argv[1:3])
a, b = trial["generated_ids"], oracle["generated_ids"]
traces = (
    [trial["prefill_logits"], *trial["decode_logits"]],
    [oracle["prefill_logits"], *oracle["decode_logits"]],
)
if not a or not b or len(traces[0]) != len(a) or len(traces[1]) != len(b):
    raise ValueError("Incomplete traces")
prefix = 0
for x, y in zip(a,b):
    if x != y:
        break
    prefix += 1
quality = [compare(x,y) for x,y in list(zip(*traces))[:prefix+1]]
print(json.dumps({"generated_ids": a, "reference_ids": b, "matching_prefix": prefix,
                  "common_prefix_steps": quality,
                  "baseline_fidelity_gate": a == b and all(x["rms"] <= 0.002 and
                      x["max_abs"] <= 0.02 and x["top10_overlap"] == 10 for x in quality)}, indent=2))
