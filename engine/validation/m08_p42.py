"""Prepare/replay the three M07 p42 witnesses or score matched forced histories."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

from m05_quality import metrics
from m06_gates import implementation
from m07_p42_trace import Source, load_trace, model_shapes, replay_rows, source_pin
from m06_modelopt import HEADER, MAGIC, swizzle_scales

ROOT = Path(__file__).resolve().parents[2]
WITNESSES = (
    ("up", "grouped", 0, "first_grouped_output_pos0"),
    ("up", "incremental", 0, "first_incremental_output_pos0"),
    ("gate", "grouped", 5, "first_grouped_changed_activation_pos5"),
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def forced_positions(reference, candidate):
    ids = reference["input_ids"]
    boundary = reference["prefill_tokens"]
    if (ids != candidate["input_ids"] or boundary != candidate["prefill_tokens"] or
            type(boundary) is not int or not 1 <= boundary < len(ids)):
        raise ValueError("different forced history or no observed targets")
    for trace in (reference, candidate):
        if trace.get("generated_ids", []):
            raise ValueError("require forced traces with no free-generated IDs")
    a = [reference["prefill_logits"], *reference["decode_logits"]]
    b = [candidate["prefill_logits"], *candidate["decode_logits"]]
    vocab = len(a[0])
    if (not vocab or len(a) != len(b) or len(a) not in (len(ids) - boundary, len(ids) - boundary + 1) or
            any(type(token) is not int or not 0 <= token < vocab for token in ids)):
        raise ValueError("invalid forced logit coverage or token IDs")
    if any(len(step) != vocab or not all(math.isfinite(x) for x in step) for step in (*a, *b)):
        raise ValueError("inconsistent vocabulary or nonfinite forced logits")
    return ids[boundary:], a, b


def nll(logits, token):
    maximum = max(logits)
    return maximum - logits[token] + math.log(math.fsum(math.exp(x - maximum) for x in logits))


def teacher_forced(reference, candidate, reference_tokenizer, candidate_tokenizer):
    if (reference_tokenizer != candidate_tokenizer or len(reference_tokenizer) != 64 or
            any(char not in "0123456789abcdef" for char in reference_tokenizer)):
        raise ValueError("tokenizer SHA-256 must match")
    targets, a, b = forced_positions(reference, candidate)
    steps = [{"target": token, "reference_nll": nll(x, token), "candidate_nll": nll(y, token),
              "logits": metrics(x, y)}
             for token, x, y in zip(targets, a[:len(targets)], b[:len(targets)], strict=True)]
    ref_nll = math.fsum(step["reference_nll"] for step in steps) / len(steps)
    trial_nll = math.fsum(step["candidate_nll"] for step in steps) / len(steps)
    return {"category": "teacher_forced_diagnostic", "tokenizer_sha256": reference_tokenizer,
            "target_ids": targets, "reference_perplexity": math.exp(ref_nll),
            "candidate_perplexity": math.exp(trial_nll), "nll_change": trial_nll - ref_nll, "steps": steps}


def prepare(source_dir, packed_dir, raw, output):
    proof = json.loads((ROOT / "reports/mission-07/p42-witnesses.json").read_text())
    pin = source_pin()
    if proof["source_revision"] != pin["revision"]:
        raise ValueError("witnesses and pinned source disagree")
    source = Source(source_dir, pin)
    shapes, _, _ = model_shapes(json.loads((source_dir / "config.json").read_text()))
    ids = proof["input_ids"]
    cases = []
    for native_tag, oracle_tag, position, label in WITNESSES:
        paths = (raw / f"p42-{native_tag}.jsonl", raw / f"p42-{oracle_tag}-final.jsonl")
        traces = []
        for path in paths:
            trace, sha = load_trace(path, shapes, ids)
            if sha != proof["sha256"][path.name]:
                raise ValueError(f"trace SHA-256 mismatch: {path.name}")
            traces.append(trace)
        witness = proof[label]
        if "same_operands_output" in witness:
            witness = witness["same_operands_output"]
        name = witness["name"]
        row = witness["rows"][0]["row"]
        native, oracle = (trace[position, name] for trace in traces)
        fields = ("activation_e2m1", "activation_ue4m3")
        if any(native[field] != oracle[field] for field in fields):
            raise ValueError(f"quantized activation differs: {name}")
        n, k = shapes[name]
        pack = packed_dir / f"{name}.p4"
        nibbles = source.read(name, "U8", (n, k // 2))
        scales = source.read(name + "_scale", "F8_E4M3", (n, k // 16))
        weight_scale = source.read(name + "_scale_2", "F32", ())
        activation_scale = source.read(name.removesuffix("weight") + "input_scale", "F32", ())
        header = struct.pack("<8sQQ", MAGIC, n, k) + weight_scale + activation_scale
        with pack.open("rb") as stream:
            if (stream.read(HEADER.size) != header or stream.read(len(nibbles)) != nibbles or
                    stream.read() != swizzle_scales(scales, n, k)):
                raise ValueError(f"packed bytes differ from source: {name}")
        replay, = replay_rows(source, native, oracle, [row])
        if replay != witness["rows"][0]:
            raise ValueError(f"exact CPU replay differs from M07 witness: {name}")
        operand_file = f"{label}.bin"
        output_bf16 = f"{label}-bf16.bin"
        with (output / operand_file).open("xb") as stream:
            stream.write(native[fields[0]])
            stream.write(swizzle_scales(native[fields[1]], 1, k))
        with (output / output_bf16).open("xb") as stream:
            stream.write(native["output_bf16"])
        cases.append({"case": label, "input_position": position, "token": ids[position], "projection": name,
                      "n": n, "k": k, "pack": pack.name, "pack_sha256": digest(pack), "operands": operand_file,
                      "operands_sha256": digest(output / operand_file), "m07_bf16": output_bf16,
                      "m07_bf16_sha256": digest(output / output_bf16), "cpu": replay})
    exact = {}
    for tag in ("grouped", "incremental"):
        ref = raw / f"p42-{tag}-final.json"
        trial = raw / "p42-up.json"
        for path in (ref, trial):
            if digest(path) != proof["sha256"][path.name]:
                raise ValueError(f"M07 logits SHA-256 mismatch: {path.name}")
        exact[tag] = implementation(json.loads(ref.read_text()), json.loads(trial.read_text()))
    return {"source_revision": pin["revision"], "input_ids": ids, "cases": cases,
            "m07_model_exact_fp32_logits": exact}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prep = modes.add_parser("prepare")
    for field in ("source", "packed", "m07", "output"):
        prep.add_argument(field, type=Path)
    score = modes.add_parser("teacher-forced")
    for field in ("reference", "candidate", "reference_tokenizer", "candidate_tokenizer"):
        score.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        result = prepare(args.source, args.packed, args.m07, args.output)
    else:
        files = (args.reference, args.candidate)
        result = teacher_forced(*(json.loads(path.read_text()) for path in files),
                                digest(args.reference_tokenizer), digest(args.candidate_tokenizer))
        result["trace_sha256"] = {key: digest(path) for key, path in zip(("reference", "candidate"), files)}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    sys.exit(main())
