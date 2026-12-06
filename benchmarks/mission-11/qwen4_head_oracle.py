#!/usr/bin/env python3
"""Compare all Feyd89 Q6 output rows with an independent FP64 head calculation."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mission-10"))
from qwen4_block_oracle import Feyd89, bf16, sigmoid


def scenarios(pack, block_trace):
    geometry = (pack.config["hc_count"], pack.config["hidden_size"])
    positions = np.arange(np.prod(geometry)).reshape(geometry)
    dense = (((positions * 37 + positions // 11) % 257) - 128) / 128
    dense *= np.array([0.25, 1, 2, 4])[:, None]
    trace = json.loads(block_trace.read_text())
    return {
        "zero": np.zeros(geometry),
        "asymmetric": dense,
        f"block0_pos9_token{trace['token_ids'][9]}": np.array(trace["tokens"][9]["block_output"]).reshape(geometry),
    }


def collapse(pack, residuals):
    streams = pack.config["hc_count"]
    epsilon = pack.config["rms_norm_eps"]
    norm = pack.dense("text/hc_head/norm").reshape(residuals.shape[1:])
    down = pack.q8("text/hc_head/down")
    up = pack.q8("text/hc_head/up")
    normalized = residuals * (1.0 + norm) / np.sqrt(np.mean(residuals**2, axis=2, keepdims=True) + epsilon)
    down_input = normalized.astype(np.float32).astype(np.float16).astype(np.float64)
    preactivation = down_input.reshape(len(residuals), -1) @ down.T / streams
    low = (preactivation * sigmoid(preactivation)).astype(np.float32).astype(np.float16)
    gates = sigmoid(low.astype(np.float64) @ up.T).reshape(residuals.shape)
    return bf16(np.mean(gates * normalized, axis=1))


def project(pack, activation):
    descriptor = pack.objects[pack.bindings["text/output_head"]["object"]]
    rows, hidden = descriptor["shape"]
    if (descriptor["format"], descriptor["layout"]) != ("q6_g64_fp16", "row_split_k128_v1"):
        raise ValueError("unexpected Feyd89 Q6 geometry")
    padded = ((hidden + 127) // 128) * 128
    groups = padded // 64
    low_stride, high_stride, scale_stride = padded // 2, padded // 4, groups * 2
    high_plane = ((rows * low_stride + 255) // 256) * 256
    scale_plane = high_plane + ((rows * high_stride + 255) // 256) * 256
    logits = np.empty((len(activation), rows))
    for start in range(0, rows, 1024):
        count = min(1024, rows - start)
        low = np.frombuffer(pack.read(descriptor, start * low_stride, count * low_stride), dtype=np.uint8)
        high = np.frombuffer(pack.read(descriptor, high_plane + start * high_stride, count * high_stride), dtype=np.uint8)
        scale = np.frombuffer(pack.read(descriptor, scale_plane + start * scale_stride, count * scale_stride), dtype="<f2")
        low = ((low[:, None] >> [0, 4]) & 15).reshape(count, groups, 64)
        high = ((high[:, None] >> [0, 2, 4, 6]) & 3).reshape(count, groups, 64)
        code = (low + (high << 4) + 32) % 64 - 32
        weight = (code * scale.astype(np.float64).reshape(count, groups, 1)).reshape(count, padded)
        logits[:, start:start + count] = activation @ weight[:, :hidden].T
    return bf16(logits)


def metrics(actual, expected):
    error = actual - expected
    return {
        "max_abs": float(np.max(np.abs(error))),
        "relative_l2": float(np.linalg.norm(error) / max(np.linalg.norm(expected), 1e-30)),
        "different": int(np.count_nonzero(error)),
        "float32_le_sha256": hashlib.sha256(actual.astype("<f4").tobytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("block_trace", type=Path)
    args = parser.parse_args()
    with args.pack.open("rb") as file:
        pack = Feyd89(file)
        cases = scenarios(pack, args.block_trace)
        residuals = bf16(np.array(list(cases.values())))
        expected = collapse(pack, residuals)
        tokenizer = json.loads(pack.tokenizer_resource())
        public_ids = sorted(set(tokenizer["model"]["vocab"].values()) | {a["id"] for a in tokenizer["added_tokens"]})
        assert public_ids == list(range(len(public_ids)))
        result = subprocess.run([args.probe, args.pack], input=residuals.astype("<f4").tobytes(),
                                stdout=subprocess.PIPE, check=True)
        actual = np.frombuffer(result.stdout, dtype="<f4").reshape(len(cases), -1)
        hidden = pack.config["hidden_size"]
        assert actual.shape[1] == hidden + pack.config["vocab_size"]
        mixed, logits = actual[:, :hidden], actual[:, hidden:]
        assert np.isfinite(actual).all() and np.array_equal(actual, bf16(actual))
        expected_logits, same_activation_logits = np.split(project(pack, np.vstack([expected, mixed])), 2)
        summary = {
            "header_sha256": pack.header_sha256,
            "block_trace_sha256": hashlib.sha256(args.block_trace.read_bytes()).hexdigest(),
            "vocab_size": pack.config["vocab_size"],
            "public_token_count": len(public_ids),
            "cases": {},
        }
    for index, name in enumerate(cases):
        hidden_error = metrics(mixed[index], expected[index])
        projection_error = metrics(logits[index], same_activation_logits[index])
        logit_error = metrics(logits[index], expected_logits[index])
        top = int(np.argmax(logits[index, :len(public_ids)]))
        reference_top = int(np.argmax(expected_logits[index, :len(public_ids)]))
        assert hidden_error["max_abs"] <= 0.00390625 and hidden_error["relative_l2"] <= 0.0002
        assert projection_error["max_abs"] <= 0.015625 and projection_error["relative_l2"] <= 0.00005
        assert logit_error["max_abs"] <= 0.015625 and logit_error["relative_l2"] <= 0.0003
        assert top == reference_top, (name, top, reference_top)
        summary["cases"][name] = {
            "collapse": hidden_error,
            "q6_same_activation": projection_error,
            "logits": logit_error,
            "public_argmax": top,
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
