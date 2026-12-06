"""Compare complete logit vectors conditioned on identical, forced token histories."""
import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine/validation"))
from m05_quality import metrics


def compare(reference, candidate):
    ids, boundary = reference["input_ids"], reference["prefill_tokens"]
    if ids != candidate["input_ids"] or boundary != candidate["prefill_tokens"]:
        raise ValueError("forced token histories differ")
    if not 1 <= boundary <= len(ids):
        raise ValueError("invalid force boundary")
    ref = [reference["prefill_logits"], *reference["decode_logits"]]
    got = [candidate["prefill_logits"], *candidate["decode_logits"]]
    if len(ref) != len(got) or len(ref) != len(ids) - boundary + 1:
        raise ValueError("logit traces have different coverage")
    vocab = len(ref[0])
    rows = []
    for position, (expected, actual) in enumerate(zip(ref, got, strict=True), boundary - 1):
        if not vocab or len(expected) != vocab or len(actual) != vocab:
            raise ValueError("logit shapes differ")
        expected, actual = array("f", expected), array("f", actual)
        if any(not math.isfinite(value) for values in (expected, actual) for value in values):
            raise ValueError("nonfinite logits")
        row = metrics(expected, actual)
        reference_top = sorted(range(vocab), key=expected.__getitem__, reverse=True)[:10]
        candidate_top = sorted(range(vocab), key=actual.__getitem__, reverse=True)[:10]
        normalization = max(abs(value) for value in expected)
        row.update(
            position=position,
            relative_rms_to_reference_rms=row["rms"] / math.sqrt(math.fsum(
                value * value for value in expected) / vocab) if normalization else None,
            exact_fp32_fraction=sum(a == b for a, b in zip(expected, actual, strict=True)) / vocab,
            reference_top10=[(i, expected[i]) for i in reference_top],
            candidate_top10=[(i, actual[i]) for i in candidate_top],
            top1_equal=reference_top[0] == candidate_top[0],
        )
        rows.append(row)
    return {"input_ids": ids, "prefill_tokens": boundary, "vocab": vocab, "positions": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    raw = [path.read_bytes() for path in (args.reference, args.candidate)]
    result = compare(*(json.loads(trace) for trace in raw))
    result["reference_sha256"], result["candidate_sha256"] = (
        hashlib.sha256(trace).hexdigest() for trace in raw
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
