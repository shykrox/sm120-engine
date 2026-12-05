"""Separate same-recipe implementation checks from quantization quality."""
import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import sys

from m05_quality import index_traces, metrics, normalized, trace_steps, validate_corpus


def binomial_upper(losses, count, alpha=0.025):
    """One-sided Clopper–Pearson upper confidence bound."""
    if not 0 <= losses <= count or not count or not 0 < alpha < 1:
        raise ValueError("invalid binomial arguments")
    if losses == count:
        return 1.0
    logs = [math.lgamma(count + 1) - math.lgamma(k + 1) - math.lgamma(count - k + 1)
            for k in range(losses + 1)]
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        terms = (coefficient + k * math.log(p) + (count - k) * math.log1p(-p)
                 for k, coefficient in enumerate(logs))
        if math.fsum(math.exp(term) for term in terms) > alpha:
            lo = p
        else:
            hi = p
    return hi


def implementation(ref, trial):
    for field in ("input_ids", "prefill_tokens", "recipe_sha256"):
        if (field in ref or field in trial) and ref.get(field) != trial.get(field):
            raise ValueError(f"implementation metadata differs: {field}")
    expected = [ref["prefill_logits"], *ref["decode_logits"]]
    actual = [trial["prefill_logits"], *trial["decode_logits"]]
    if not expected[0] or len(expected) != len(actual):
        raise ValueError("implementation traces must have identical coverage")
    results = []
    for a, b in zip(expected, actual, strict=True):
        if len(a) != len(expected[0]) or len(a) != len(b):
            raise ValueError("inconsistent implementation logit shapes")
        if not all(math.isfinite(x) for x in (*a, *b)):
            raise ValueError("nonfinite implementation trace")
        # Both runtime traces export FP32 logits, with different JSON precision.
        results.append(metrics(array("f", a), array("f", b)))
    return {"category": "same_recipe_implementation", "comparison_dtype": "fp32",
            "pass": all(result["max_abs"] == 0 for result in results),
            "compared_logits": sum(len(a) for a in expected),
            "alignment_metadata": [field for field in ("input_ids", "prefill_tokens", "recipe_sha256")
                                   if field in ref and field in trial],
            "steps": results}


def quality(corpus, reference, candidate, split):
    validate_corpus(corpus)
    cases = [case for case in corpus if case["split"] == split]
    if not cases:
        raise ValueError("split is empty")
    keys = {case["id"] for case in cases}
    candidates = index_traces(candidate, keys)
    refs = index_traces(reference, keys)
    rows = []
    for case in cases:
        key = case["id"]
        a, b = refs[key], candidates[key]
        steps = trace_steps(a, case["generate"]), trace_steps(b, case["generate"])
        if a["input_ids"] != b["input_ids"]:
            raise ValueError("input IDs differ")
        for trace in (a, b):
            tokens = trace["generated_ids"]
            if any(i in (151643, 151645) for i in tokens[:-1]) or (
                len(tokens) != case["generate"] and tokens[-1] not in (151643, 151645)
            ):
                raise ValueError(f"{key}: generation stopped outside EOS or budget")
        common = 0
        for x, y in zip(a["generated_ids"], b["generated_ids"]):
            if x != y:
                break
            common += 1
        target = normalized(case["expected"])
        rows.append({"id": key, "reference_correct": normalized(a["text"]) == target,
                     "candidate_correct": normalized(b["text"]) == target,
                     "shared_greedy_prefix": common,
                     "common_history_logits": [metrics(x, y) for x, y in
                        list(zip(*steps))[:common + 1]]})
    count = len(rows)
    before = sum(r["reference_correct"] for r in rows)
    after = sum(r["candidate_correct"] for r in rows)
    losses = sum(r["reference_correct"] and not r["candidate_correct"] for r in rows)
    change = (after - before) / count
    upper = binomial_upper(losses, count)
    return {"category": "quantization_quality", "split": split, "count": count,
            "reference_correct": before, "candidate_correct": after,
            "net_change": change, "paired_losses": losses, "paired_loss_upper": upper,
            "qualification": "smoke_only",
            "descriptive_noninferiority": change >= -0.02 and upper <= 0.05, "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--same-recipe", help="identity of the frozen quantized recipe and forced token trace")
    mode.add_argument("--quality-split", choices=("validation", "test"))
    parser.add_argument("--corpus", type=Path)
    args = parser.parse_args()
    paths = [args.reference, args.candidate]
    if args.quality_split:
        if not args.corpus:
            parser.error("--quality-split requires --corpus")
        paths.append(args.corpus)
    data = [path.read_bytes() for path in paths]
    docs = [json.loads(raw) for raw in data]
    if args.same_recipe:
        result = implementation(*docs) | {"same_recipe_declaration": args.same_recipe}
    else:
        result = quality(docs[2], docs[0], docs[1], args.quality_split)
    result["sha256"] = {path.name + f":{i}": hashlib.sha256(raw).hexdigest()
                        for i, (path, raw) in enumerate(zip(paths, data, strict=True))}
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(args.same_recipe is not None and not result["pass"])


if __name__ == "__main__":
    sys.exit(main())
