#!/usr/bin/env python3
"""Compare a QSA trace against NumPy contractions and direct NInfer plane reads."""

import argparse
from contextlib import ExitStack
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from engine.tests.qwen4_experts_oracle import Pack, align


def q8(pack, name, row=None):
    obj, first, rows = pack.matrix(name)
    parent_rows, columns = obj["shape"]
    if row is not None:
        if not 0 <= row < rows:
            raise ValueError(f"row {row} outside {name}")
        first, rows = first + row, 1
    if (obj["format"], obj["layout"]) != ("q8_g32_fp16", "row_split_k128_v1"):
        raise ValueError(f"unexpected Q8 layout for {name}")
    width = align(columns, 128)
    groups = width // 32
    scale_base = align(parent_rows * width, 256)
    codes = pack.take(obj, first * width, rows * width)
    scales = pack.take(obj, scale_base + first * groups * 2, rows * groups * 2)
    values = np.frombuffer(codes, dtype=np.int8).reshape(rows, groups, 32)
    scale = np.frombuffer(scales, dtype="<f2").astype(np.float64).reshape(rows, groups, 1)
    return (values * scale).reshape(rows, width)[:, :columns]


def norm_weights(pack, name):
    obj = pack.objects[pack.bindings[name]["object"]]
    if (obj["format"], obj["layout"]) != ("bf16", "contiguous_le_v1"):
        raise ValueError(f"unexpected norm layout for {name}")
    raw = pack.take(obj, 0, obj["bytes"])
    return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)


def bf16(x):
    words = np.asarray(x, dtype=np.float32).view(np.uint32)
    rounded = (words + 0x7fff + ((words >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view(np.float32).astype(np.float64)


def fp16(x):
    return np.asarray(x, dtype=np.float16).astype(np.float64)


def rms(x, weights, epsilon):
    return x * (1 + weights) / np.sqrt(np.mean(np.square(x), axis=-1, keepdims=True) + epsilon)


def rope(x, positions, frequency):
    angle = positions[:, None, None] * frequency
    half = frequency.size
    rotated = x[..., :half] + 1j * x[..., half:2 * half]
    rotated *= np.exp(1j * angle)
    return np.concatenate([rotated.real, rotated.imag, x[..., 2 * half:]], axis=-1)


def selected_attention(query, keys, values, split_width):
    logits = np.einsum("hd,khd->kh", query, keys) / np.sqrt(query.shape[-1])
    maximum = logits.max(axis=0)
    numerator = np.zeros_like(query)
    denominator = np.zeros(query.shape[0])
    for first in range(0, logits.shape[0], split_width):
        end = min(first + split_width, logits.shape[0])
        local_max = np.full(query.shape[0], -np.inf)
        local_numerator = np.zeros_like(query)
        local_denominator = np.zeros(query.shape[0])
        for start in range(first, end, 32):
            stop = min(start + 32, end)
            tile = logits[start:stop]
            new_max = np.maximum(tile.max(axis=0), local_max)
            rescale = np.exp(local_max - new_max)
            exponents = np.exp(tile - new_max)
            local_numerator *= rescale[:, None]
            local_numerator += np.einsum("kh,khd->hd", fp16(exponents), values[start:stop])
            local_denominator = rescale * local_denominator + exponents.sum(axis=0)
            local_max = new_max
        rescale = np.exp(local_max - maximum)
        numerator += rescale[:, None] * local_numerator
        denominator += rescale * local_denominator
    return bf16(numerator / denominator[:, None])


def evaluate(pack, layer, ids, positions):
    cfg = pack.config
    prefix = f"text/layers/{layer}/attention/"
    heads, kv_heads, dim = (cfg[key] for key in ("num_attention_heads", "num_key_value_heads", "head_dim"))
    index_heads, index_dim = (cfg[key] for key in ("indexer_n_heads", "indexer_head_dim"))
    ratio, budget = (cfg[key] for key in ("indexer_compress_ratio", "indexer_budget"))
    eps = cfg["rms_norm_eps"]
    rope_cfg = cfg["rope_parameters"]
    half = int(dim * rope_cfg["partial_rotary_factor"]) // 2
    frequency = 1 / rope_cfg["rope_theta"] ** (np.arange(half) / half)
    max_selected = budget + ratio - 1
    wanted = min(-(-256 // kv_heads), -(-max_selected // 32))
    key_tiles = align(max_selected, 16) // 16
    split_width = align(key_tiles, wanted) // wanted * 16

    distinct, inverse = np.unique(ids, return_inverse=True)
    x = bf16(np.vstack([q8(pack, "text/token_embedding", row=int(token)) for token in distinct]))

    def project(name):
        return bf16(x @ q8(pack, prefix + name).T)[inverse]

    def offset(x, name):
        return rms(x, norm_weights(pack, prefix + name), eps)

    axis = np.arange(len(ids))
    queries = project("query").reshape(len(ids), heads, dim)
    keys = project("key").reshape(len(ids), kv_heads, dim)
    queries = bf16(rope(bf16(offset(queries, "query_norm")), axis, frequency))
    keys = bf16(rope(bf16(offset(keys, "key_norm")), axis, frequency))
    values = fp16(project("value")).reshape(len(ids), kv_heads, dim)
    index_query = project("indexer_query").reshape(len(ids), index_heads, index_dim)
    index_query = fp16(rope(offset(index_query, "indexer_query_norm"), axis, frequency))
    index_keys = project("indexer_key")
    blocks = len(ids) // ratio
    pooled = bf16(index_keys[:blocks * ratio].reshape(blocks, ratio, index_dim).mean(axis=1))
    pooled = offset(pooled[:, None, :], "indexer_key_norm")
    pooled = fp16(bf16(rope(pooled, axis[:blocks * ratio:ratio], frequency))).reshape(blocks, index_dim)
    gate = project("gate").reshape(len(ids), heads, dim)
    output = q8(pack, prefix + "output")
    grouped_kv = np.repeat(np.arange(kv_heads), heads // kv_heads)

    for p in positions:
        full = (p + 1) // ratio
        limit = budget // ratio
        scores = np.array([])
        if full <= limit:
            selected = np.arange(p + 1)
        else:
            scores = np.maximum(index_query[p] @ pooled[:full].T, 0).sum(axis=0) / np.sqrt(index_dim)
            candidates = np.lexsort((np.arange(full), -scores))[:limit]
            kept = np.sort(candidates)[:, None] * ratio + np.arange(ratio)
            selected = np.concatenate([kept.ravel(), np.arange(full * ratio, p + 1)])
        attended = selected_attention(queries[p], keys[selected][:, grouped_kv],
                                      values[selected][:, grouped_kv], split_width)
        gated = bf16(attended * np.exp(-np.logaddexp(0.0, -gate[p])))
        yield dict(position=p, query=queries[p].ravel(), key=keys[p].ravel(), value=values[p].ravel(),
                   index_query=index_query[p].ravel(), index_key=index_keys[p],
                   pooled_key=pooled[full - 1] if (p + 1) % ratio == 0 else np.array([]),
                   block_scores=scores, selected=selected, attended=attended.ravel(),
                   gated=gated.ravel(), output=bf16(output @ gated.ravel()))


def compare(actual, expected):
    positions = []
    measures = {}
    for got, ref in zip(actual, expected, strict=True):
        if got["position"] != ref["position"] or list(ref["selected"]) != got["selected"]:
            raise ValueError(f"different causal selection at position {ref['position']}")
        visible = got["position"] + 1
        competing = np.sort(ref["block_scores"])
        blocked = visible - len(got["selected"])
        block_gap = None if not blocked else float(competing[blocked // 4] - competing[blocked // 4 - 1])
        positions.append(dict(position=got["position"], selected=len(got["selected"]),
                              omitted=sorted(set(range(visible)).difference(got["selected"])),
                              block_score_gap=block_gap))
        for key in ref.keys() - {"position", "selected"}:
            baseline = ref[key]
            observed = np.asarray(got[key], dtype=np.float32).astype(np.float64)
            if baseline.shape != observed.shape or not np.isfinite(observed).all():
                raise ValueError(f"invalid C++ output shape or value for {key}")
            if not observed.size:
                continue
            delta = baseline - observed
            measure = measures.setdefault(key, [0.0, 0.0, 0.0, 0, hashlib.sha256()])
            measure[0] = max(measure[0], float(np.max(np.abs(delta))))
            measure[1] += float(delta @ delta)
            measure[2] += float(baseline @ baseline)
            measure[3] += baseline.size
            measure[4].update(baseline.astype("<f4").tobytes())
    fields = {key: dict(max_abs=maximum, relative_l2=float(np.sqrt(error / (total or 1))),
                        values=n, oracle_fp32_sha256=digest.hexdigest())
              for key, (maximum, error, total, n, digest) in sorted(measures.items())}
    for key, row in fields.items():
        if row["relative_l2"] > 0.005:
            raise ValueError(f"{key} relative L2 exceeds 0.5%: {row['relative_l2']}")
    return dict(positions=positions, comparison=fields)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pack", type=Path)
    cli.add_argument("trace", type=Path)
    cli.add_argument("--layer", type=int, default=3)
    cli.add_argument("--repeat-to", type=int)
    cli.add_argument("--ids", type=int, nargs="+", required=True)
    args = cli.parse_args()
    count = len(args.ids) if args.repeat_to is None else args.repeat_to
    ids = list(itertools.islice(itertools.cycle(args.ids), count))
    with args.trace.open() as trace:
        actual = [json.loads(line) for line in trace]
    positions = [row["position"] for row in actual]
    if not positions or positions != list(range(count - len(positions), count)):
        raise ValueError("trace must contain a consecutive suffix ending at the final token")
    with ExitStack() as stack:
        pack = Pack(args.pack, stack)
        data = compare(actual, evaluate(pack, args.layer, ids, positions))
        print(json.dumps(dict(layer=args.layer, ids_pattern=args.ids, tokens=count,
                              numpy=np.__version__, metadata_sha256=pack.metadata_sha256,
                              payload_bytes_read=pack.bytes_read, **data), indent=2))


if __name__ == "__main__":
    main()
