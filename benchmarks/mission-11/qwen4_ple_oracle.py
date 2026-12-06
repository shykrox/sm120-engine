#!/usr/bin/env python3
"""Check CPU PLE on independently decoded Feyd89 rows, weights and causal inputs."""

import argparse
from contextlib import ExitStack
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from engine.tests.qwen4_experts_oracle import Pack, align

spec = importlib.util.spec_from_file_location("ple_probe", ROOT / "benchmarks/mission-10/ple_probe.py")
ple_probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ple_probe)


def bf16(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)


def read_bf16(data):
    return (np.frombuffer(data, dtype="<u2").astype(np.uint32) << 16).view(np.float32)


def e4m3fn():
    codes = np.arange(256)
    exp, mantissa = (codes >> 3) & 15, codes & 7
    value = np.where(exp == 0, mantissa / 512, np.ldexp(1 + mantissa / 8, exp - 7))
    value[(codes & 127) == 127] = np.nan
    return np.where(codes < 128, value, -value).astype(np.float32)


def q8(pack, name):
    obj, first, count = pack.matrix(name)
    rows, columns = obj["shape"]
    width = align(columns, 128)
    groups = width // 32
    if obj["format"] != "q8_g32_fp16" or obj["layout"] != "row_split_k128_v1":
        raise ValueError(f"incorrect projection storage in {name}")
    codes = np.frombuffer(pack.take(obj, first * width, count * width), dtype=np.int8)
    scale_plane = align(rows * width, 256)
    scale_bytes = pack.take(obj, scale_plane + first * groups * 2, count * groups * 2)
    scales = np.frombuffer(scale_bytes, dtype="<f2").astype(np.float64)
    return (codes.reshape(count, groups, 32) * scales.reshape(count, groups, 1)).reshape(count, width)[:, :columns]


def dense(pack, name):
    obj = pack.objects[pack.bindings[name]["object"]]
    if obj["format"] != "bf16" or obj["layout"] != "contiguous_le_v1":
        raise ValueError(f"incorrect BF16 storage in {name}")
    return read_bf16(pack.take(obj, 0, obj["bytes"])).reshape(obj["shape"])


def sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -x))


class Reference:
    def __init__(self, pack):
        self.pack = pack
        cfg = pack.config
        self.layer, = cfg["ple_layer_ids"]
        base = f"text/layers/{self.layer - 1}/ple/"
        self.table = pack.objects[pack.bindings[base + "table"]["object"]]
        if (self.table["format"], self.table["layout"]) != ("fp8_e4m3fn_row_bf16", "row_scale_v1"):
            raise ValueError("unexpected PLE table representation")
        self.streams, self.hidden = cfg["hc_count"], cfg["hidden_size"]
        self.taps, self.dilation = cfg["ple_conv_kernel_size"], cfg["ngram_size"]
        self.eps = cfg["rms_norm_eps"]
        self.projection = np.concatenate([q8(pack, base + name) for name in ("key", "value")])
        self.norms = {name: 1 + dense(pack, base + f"{name}_norm").reshape(self.streams, self.hidden)
                      for name in ("query", "key", "conv")}
        self.conv = dense(pack, base + "convolution").reshape(self.taps, self.streams, self.hidden)

    def evaluate(self, ids, residual):
        num_rows, rows = ple_probe.row_queries(self.pack.config, ids)
        n, width = self.table["shape"]
        if num_rows != n:
            raise ValueError("hash geometry differs from pack")
        scale_plane = align(n * width, 256)
        lut = e4m3fn()
        raw = hashlib.sha256()
        values = []
        for query in rows:
            decoded = []
            for row in query:
                codes = self.pack.take(self.table, row * width, width)
                scale = self.pack.take(self.table, scale_plane + row * 2, 2)
                raw.update(codes)
                raw.update(scale)
                decoded.append(bf16(lut[np.frombuffer(codes, dtype=np.uint8)] * read_bf16(scale)))
            values.append(np.concatenate(decoded))
        embedding = np.stack(values)
        key_value = bf16(embedding @ self.projection.T)
        wide = self.streams * self.hidden
        k = key_value[:, :wide].reshape(-1, self.streams, self.hidden).astype(np.float64)
        v = key_value[:, None, wide:].astype(np.float64)
        q = bf16(residual).reshape(k.shape).astype(np.float64)

        q_norm = np.sqrt(np.mean(q * q, axis=2) + self.eps)
        k_norm = np.sqrt(np.mean(k * k, axis=2) + self.eps)
        qk = np.sum(q * self.norms["query"] * k * self.norms["key"], axis=2)
        correlation = qk / (q_norm * k_norm * np.sqrt(self.hidden))
        gate = sigmoid(np.sign(correlation) * np.sqrt(np.maximum(np.abs(correlation), 1e-6)))
        gated = bf16(gate[..., None] * v)
        rms = np.sqrt(np.mean(gated.astype(np.float64) ** 2, axis=2, keepdims=True) + self.eps)
        normalized = bf16(gated / rms * self.norms["conv"])

        # Whole-sequence causal convolution. Direct slices avoid reproducing the C++ ring.
        convolution = np.zeros_like(q)
        lag_contributions = {}
        for delay, weight in zip(reversed(range(0, self.taps * self.dilation, self.dilation)), self.conv):
            if delay < len(ids):
                delta = normalized[:len(ids) - delay] * weight
                convolution[delay:] += delta
                lag_contributions[delay] = float(np.max(np.abs(delta)))
        convolution *= sigmoid(convolution)
        output = bf16(q + gated + convolution)
        return {
            "rows": np.asarray(rows, dtype="<u8"), "embedding": embedding,
            "key_value": key_value, "gates": gate, "gated": gated.reshape(len(ids), wide),
            "normalized": normalized.reshape(len(ids), wide),
            "convolution": convolution.reshape(len(ids), wide), "output": output.reshape(len(ids), wide),
        }, raw.hexdigest(), lag_contributions


def compare(binary, pack, model, ids, residual):
    expected, digest, lags = model.evaluate(ids, residual)
    completed = subprocess.run([str(binary), str(pack), *map(str, ids)],
                               input=residual.astype("<f4").tobytes(), capture_output=True, check=True)
    layout = np.dtype([(name, "<u8" if name == "rows" else "<f4", data.shape[1:])
                       for name, data in expected.items()])
    actual = np.frombuffer(completed.stdout, dtype=layout)
    if len(actual) != len(ids):
        raise ValueError("unexpected probe record count")
    stats = {}
    limits = {
        "key_value": 4e-4, "gates": 3e-4, "gated": 4e-4,
        "normalized": 7e-4, "convolution": 1e-3, "output": 1e-3,
    }
    for name, want in expected.items():
        got = actual[name]
        if not np.isfinite(got).all():
            raise ValueError(f"non-finite output for {name}")
        if name in ("rows", "embedding") and got.tobytes() != want.tobytes():
            raise ValueError(f"{name}: exact byte comparison failed")
        diff = got.astype(np.float64) - want.astype(np.float64)
        rel = float(np.linalg.norm(diff) / max(np.linalg.norm(want), 1e-30))
        stats[name] = {"max_abs": float(np.max(np.abs(diff))), "relative_l2": rel,
                       "exact": int(np.count_nonzero(got == want)), "elements": int(got.size)}
        if name in limits and rel > limits[name]:
            raise ValueError(f"{name}: relative L2 {rel}, expected at most {limits[name]}")
    return {"ids": ids, "rows": expected["rows"].tolist(), "row_payload_sha256": digest,
            "lag_max_abs": lags, "rollback_accepted": [0, 1, 3], "numerics": stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--block-trace", type=Path, help="M10 block-forward JSON with block_output")
    args = parser.parse_args()
    with ExitStack() as stack:
        pack = Pack(args.pack, stack)
        model = Reference(pack)
        eos, last = pack.config["eos_token_id"], pack.config["vocab_size"] - 1
        ids = [42, 17, 0, 888, 5, eos, 42, 313, last, 42, 0, eos, eos, 42]
        width = model.streams * model.hidden
        residual = ((np.arange(len(ids) * width).reshape(-1, width) * 29 % 2053) - 1026) / 4096
        residual[0, :model.hidden] = 0
        synthetic = compare(args.binary, args.pack, model, ids, residual)
        if synthetic["rows"][0] != synthetic["rows"][6] or synthetic["rows"][0] != synthetic["rows"][13]:
            raise ValueError("expected identical hashes at sequence start and after EOS")
        if synthetic["rows"][0] == synthetic["rows"][9] or min(synthetic["lag_max_abs"].values()) <= 0:
            raise ValueError("fixture must exercise previous tokens and all convolution taps")
        result = {"pack": args.pack.name, "metadata_sha256": pack.metadata_sha256,
                  "layer_zero_based": model.layer - 1, "synthetic": synthetic}
        if args.block_trace is not None:
            trace = json.loads(args.block_trace.read_bytes())
            residual = np.asarray([t["block_output"] for t in trace["tokens"]])
            result["layer0_residual"] = compare(args.binary, args.pack, model, trace["token_ids"], residual)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
