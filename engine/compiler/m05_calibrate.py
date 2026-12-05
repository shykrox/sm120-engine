"""Evaluate calibrated E4M3 scale selection on actual first-layer projection slices."""
import argparse
from bisect import bisect_left
import json
import math
from pathlib import Path

from m05_nvfp4 import (
    BF16_SOURCE, CHECKPOINTS, E2M1, FIRST_ROW, ROW_COUNT, bf16, e4m3,
    error_metrics, local_checkpoint, p41_slice, sha256,
)

SCALES = tuple(map(e4m3, range(127)))


def nearest(table, value):
    high = bisect_left(table, value)
    return min((max(0, high - 1), min(len(table) - 1, high)),
               key=lambda i: (abs(table[i] - value), i % 2))


def levels(weight, scale):
    if not scale:
        return [0.] * len(weight)
    return [math.copysign(scale * E2M1[nearest(E2M1, abs(x) / scale)], x) for x in weight]


def select_block(weight, global_scale, importance):
    peak = max(map(abs, weight)) / global_scale
    centers = [nearest(SCALES, peak / divisor) for divisor in (6, 4)]
    codes = sorted({min(126, max(0, center + offset))
                    for center in centers for offset in (-2, -1, 0, 1, 2)})
    candidates = [levels(weight, SCALES[code] * global_scale) for code in codes]
    return min(candidates, key=lambda rounded:
               math.fsum(factor * (a - b) ** 2 for a, b, factor in zip(weight, rounded, importance, strict=True)))


def reconstruct(weight, width, global_scale, importance):
    return [element for start in range(0, len(weight), 16)
            for element in select_block(weight[start:start + 16], global_scale,
                                        importance[start % width:start % width + 16])]


def projection(weight, width, inputs):
    return [math.fsum(x * w for x, w in zip(row, weight[start:start + width], strict=True))
            for row in inputs for start in range(0, len(weight), width)]


def run(tokens, model_dir, packed_dir):
    model = local_checkpoint(model_dir, json.loads(BF16_SOURCE.read_text()))
    config = model.config
    width, vocab = config["hidden_size"], config["vocab_size"]
    norm = bf16(model.sample("model.layers.0.input_layernorm.weight", "BF16", (width,), 0, width))
    if set(tokens) != {"calibration", "validation"} or any(
        not ids or any(type(i) is not int or not 0 <= i < vocab for i in ids) for ids in tokens.values()
    ):
        raise ValueError("calibration and validation IDs must be nonempty and in vocabulary")
    if set(tokens["calibration"]) & set(tokens["validation"]):
        raise ValueError("calibration and validation embedding IDs must be disjoint")

    def activation(token):
        row = bf16(model.sample("model.embed_tokens.weight", "BF16", (vocab, width), token))
        inverse = 1 / math.sqrt(math.fsum(x * x for x in row) / width + config["rms_norm_eps"])
        return [x * inverse * scale for x, scale in zip(row, norm, strict=True)]

    # Embedding samples are token-local at the first pre-attention RMSNorm.
    states = {name: [activation(token) for token in ids] for name, ids in tokens.items()}
    variance = [math.fsum(x * x for x in channel) / len(channel)
                for channel in zip(*states["calibration"])]
    result = {}
    for family, heads in (("q_proj", config["num_attention_heads"]),
                          ("k_proj", config["num_key_value_heads"]),
                          ("v_proj", config["num_key_value_heads"])):
        key = f"model.layers.0.self_attn.{family}.weight"
        rows = heads * config["head_dim"]
        reference = bf16(model.sample(key, "BF16", (rows, width), FIRST_ROW, ROW_COUNT))
        packed, evidence = p41_slice(packed_dir, key, rows, width)
        scale = evidence["weight_scale_multiplier"]
        choices = {
            "p41": packed,
            "mse": reconstruct(reference, width, scale, [1.] * width),
            "calibrated_mse": reconstruct(reference, width, scale, variance),
        }
        target = projection(reference, width, states["validation"])
        result[family] = {
            name: {"weights": error_metrics(reference, candidate),
                   "validation_projection": error_metrics(target, projection(candidate, width, states["validation"]))}
            for name, candidate in choices.items()
        }
    return {"sample_rows": [FIRST_ROW, FIRST_ROW + ROW_COUNT], "tokens": tokens, "results": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokens", type=Path)
    parser.add_argument("--model", default=CHECKPOINTS / "Qwen3-8B", type=Path)
    parser.add_argument("--packed", default=CHECKPOINTS / "Qwen3-8B-sm120p41", type=Path)
    args = parser.parse_args()
    raw = args.tokens.read_bytes()
    result = run(json.loads(raw), args.model, args.packed)
    print(json.dumps({"tokens_sha256": sha256(raw), **result}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
