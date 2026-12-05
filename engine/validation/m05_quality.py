"""CPU-only evaluation of paired M04-format traces; no model execution."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

# Frozen before campaign: M04 BF16 fidelity; exact-match non-inferiority.
MAX_RMS = 0.002
MAX_ABS = 0.02


def normalized(text):
    return " ".join(text.strip().casefold().split())


def validate_corpus(corpus):
    if not isinstance(corpus, list) or not corpus:
        raise ValueError("corpus must be a nonempty list")
    ids, prompts = set(), set()
    for case in corpus:
        if not isinstance(case, dict) or any(not isinstance(case.get(k), str) or not case[k].strip() for k in ("id", "prompt", "expected", "split", "category")):
            raise ValueError("invalid corpus case")
        if case["split"] not in {"calibration", "validation", "test"} or type(case.get("generate")) is not int or case["generate"] < 1:
            raise ValueError("invalid split or generation limit")
        prompt = normalized(case["prompt"])
        if case["id"] in ids or prompt in prompts:
            raise ValueError("duplicate id or normalized prompt")
        ids.add(case["id"])
        prompts.add(prompt)


def index_traces(rows, ids):
    if not isinstance(rows, list) or any(not isinstance(x, dict) or not isinstance(x.get("id"), str) for x in rows):
        raise ValueError("traces must be a list of identified cases")
    indexed = {x["id"]: x for x in rows}
    if len(indexed) != len(rows) or set(indexed) != ids:
        raise ValueError("trace case IDs must match the selected split exactly")
    return indexed


def trace_steps(trace, limit):
    ids = trace.get("generated_ids")
    inputs = trace.get("input_ids")
    decodes = trace.get("decode_logits")
    if not isinstance(ids, list) or not ids or len(ids) > limit or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("invalid generated IDs")
    if not isinstance(inputs, list) or not inputs or any(type(i) is not int or i < 0 for i in inputs):
        raise ValueError("invalid input IDs")
    if not isinstance(decodes, list) or len(decodes) != len(ids)-1 or not isinstance(trace.get("text"), str):
        raise ValueError("incomplete trace or decoded text")
    steps = [trace.get("prefill_logits"), *decodes]
    width = None
    for token, scores in zip(ids, steps):
        if not isinstance(scores, list) or not scores or any(type(x) not in (int, float) or not math.isfinite(x) for x in scores):
            raise ValueError("invalid logits")
        if width is None:
            width = len(scores)
        if len(scores) != width or token >= width or token != max(range(width), key=scores.__getitem__):
            raise ValueError("inconsistent logits or non-greedy token")
    return steps


def metrics(ref, candidate):
    if len(ref) != len(candidate):
        raise ValueError("vocabulary sizes differ")
    diff = [a-b for a, b in zip(ref, candidate)]
    k = min(10, len(ref))
    top = lambda x: set(sorted(range(len(x)), key=x.__getitem__)[-k:])
    def logsoftmax(x):
        m = max(x)
        z = math.log(math.fsum(math.exp(v-m) for v in x))
        return [v-m-z for v in x]
    p, q = logsoftmax(ref), logsoftmax(candidate)
    return {"max_abs": max(map(abs, diff)),
            "rms": math.sqrt(math.fsum(d*d for d in diff)/len(diff)),
            "kl_reference_candidate": max(0.0, math.fsum(math.exp(a)*(a-b) for a,b in zip(p,q))),
            "top10_overlap": len(top(ref) & top(candidate)), "top_k": k}


def evaluate(corpus, reference, candidate, split):
    validate_corpus(corpus)
    selected = [c for c in corpus if c["split"] == split]
    if not selected:
        raise ValueError("selected split is empty")
    ids = {x["id"] for x in selected}
    refs, candidates = index_traces(reference, ids), index_traces(candidate, ids)
    cases = []
    for case in selected:
        a, b = refs[case["id"]], candidates[case["id"]]
        sa, sb = trace_steps(a, case["generate"]), trace_steps(b, case["generate"])
        if a["input_ids"] != b["input_ids"]:
            raise ValueError("input IDs differ")
        common = 0
        for x, y in zip(a["generated_ids"], b["generated_ids"]):
            if x != y:
                break
            common += 1
        steps = [metrics(x, y) for x, y in list(zip(sa, sb))[:common+1]]
        fidelity = a["generated_ids"] == b["generated_ids"] and all(m["rms"] <= MAX_RMS and m["max_abs"] <= MAX_ABS and m["top10_overlap"] == m["top_k"] for m in steps)
        cases.append({"id": case["id"], "category": case["category"], "matching_prefix": common,
                      "steps": steps, "fidelity_pass": fidelity,
                      "reference_correct": normalized(a["text"]) == normalized(case["expected"]),
                      "candidate_correct": normalized(b["text"]) == normalized(case["expected"])})
    ref_correct = sum(c["reference_correct"] for c in cases)
    candidate_correct = sum(c["candidate_correct"] for c in cases)
    return {"split": split, "count": len(cases), "reference_correct": ref_correct,
            "candidate_correct": candidate_correct,
            "fidelity_pass": all(c["fidelity_pass"] for c in cases),
            "task_noninferiority_pass": candidate_correct >= ref_correct,
            "cases": cases}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--split", choices=("validation", "test"), required=True)
    args = p.parse_args()
    paths = (args.corpus, args.reference, args.candidate)
    blobs = [path.read_bytes() for path in paths]
    result = evaluate(*(json.loads(x) for x in blobs), args.split)
    result["input_sha256"] = dict(zip(("corpus", "reference", "candidate"), (hashlib.sha256(x).hexdigest() for x in blobs)))
    print(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False))
    return 0 if result["fidelity_pass"] and result["task_noninferiority_pass"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        print(f"invalid evaluation: {error}", file=sys.stderr)
        sys.exit(2)
