#!/usr/bin/env python3
"""Independently replay the Feyd89 first-block attention and FFN entry on CPU."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np


class Feyd89:
    def __init__(self, file):
        self.fd = file.fileno()
        magic, header_size, self.artifact = struct.unpack("<8sQ16s", os.pread(self.fd, 32, 0))
        if magic != b"NINFER\0\3" or self.artifact.hex() != "8f8df16930674198ab5a5b21c259eb90":
            raise ValueError("expected the pinned Feyd89 NInfer v3 pack")
        header = os.pread(self.fd, header_size, 32)
        self.header_sha256 = hashlib.sha256(header).hexdigest()
        self.directory = json.loads(header)
        self.start = ((32 + header_size + 4095) // 4096) * 4096
        self.payload = self.directory["files"][0]["payload_bytes"]
        self.objects = {x["id"]: x for x in self.directory["objects"]}
        self.bindings = self.directory["bindings"]
        self.config = self.directory["components"]["text"]["config"]

    def read(self, record, offset, length):
        logical = record["offset"] + offset
        if offset < 0 or offset + length > record["bytes"] or logical + length > self.payload:
            raise ValueError("oracle range exceeds first pack file")
        data = os.pread(self.fd, length, self.start + logical)
        if len(data) != length:
            raise ValueError("short oracle read")
        return data

    def tokenizer_resource(self):
        record = self.objects[self.directory["components"]["text"]["resources"]["tokenizer.json"]]
        return self.read(record, 0, record["bytes"])

    def q8(self, key, *, row=None):
        binding = self.bindings[key]
        if "object" in binding:
            record = self.objects[binding["object"]]
            parent_rows, columns = record["shape"]
            first, count = 0, parent_rows
        else:
            part, = binding["parts"]
            record = self.objects[part["object"]]
            parent_rows, columns = record["shape"]
            first, end = [x // columns for x in part["range"]]
            count = end - first
        if row is not None:
            if not 0 <= row < count:
                raise ValueError("token ID outside pinned vocabulary")
            first, count = first + row, 1
        if (record["format"], record["layout"]) != ("q8_g32_fp16", "row_split_k128_v1"):
            raise ValueError(f"unsupported Q8 oracle layout in {key}")
        stride = ((columns + 127) // 128) * 128
        groups = stride // 32
        scales_start = ((parent_rows * stride + 255) // 256) * 256
        code_data = self.read(record, first * stride, count * stride)
        scale_data = self.read(record, scales_start + first * groups * 2, count * groups * 2)
        codes = np.frombuffer(code_data, dtype=np.int8).reshape(count, groups, 32)
        scales = np.frombuffer(scale_data, dtype="<f2").astype(np.float64).reshape(count, groups, 1)
        return (codes * scales).reshape(count, stride)[:, :columns]

    def dense(self, name):
        record = self.objects[self.bindings[name]["object"]]
        data = self.read(record, 0, record["bytes"])
        if record["format"] == "bf16":
            values = (np.frombuffer(data, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        elif record["format"] == "fp32":
            values = np.frombuffer(data, dtype="<f4")
        else:
            raise ValueError(f"unsupported dense oracle layout in {name}")
        return values.reshape(record["shape"]).astype(np.float64)


def bf16(x):
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    rounded = (bits + 32767 + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view(np.float32).astype(np.float64)


def sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -x))


def rms(x, epsilon):
    return x / np.sqrt(np.mean(np.square(x), axis=-1, keepdims=True) + epsilon)


def mix(pack, sublayer):
    base = f"text/layers/0/{sublayer}/"
    norm = pack.dense(base + "norm")
    down = pack.q8(base + "down")
    up = pack.q8(base + "up")
    inj = pack.q8(base + "inject")
    streams = pack.config["hc_count"]
    epsilon = pack.config["rms_norm_eps"]

    def compute(wide):
        normalized = bf16(rms(wide, epsilon) * (1.0 + norm.reshape(wide.shape)))
        projection = bf16(down @ normalized.ravel()) / streams
        hidden = bf16(projection * sigmoid(projection))
        mix_gate = sigmoid(bf16(up @ hidden)).reshape(wide.shape)
        inject = 2.0 * sigmoid(bf16(inj @ normalized.ravel()) / streams)
        return bf16(np.mean(mix_gate * normalized, axis=0)), inject

    return compute


def evaluate(pack, ids):
    base = "text/layers/0/gdn/"
    cfg = pack.config
    q_heads = cfg["linear_num_key_heads"]
    v_heads = cfg["linear_num_value_heads"]
    dk, dv = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
    conv = pack.dense(base + "convolution")
    proj = {key: pack.q8(base + key) for key in (
        "query", "key", "value", "z", "a_projection", "b_projection", "output")}
    a_log, dt_bias, gdn_norm = [pack.dense(base + k) for k in ("a_log", "dt_bias", "norm")]
    attn = mix(pack, "attn_hc")
    ffn = mix(pack, "ffn_hc")
    # K-major state per value head, each step uses one rank-one update.
    state = np.zeros((v_heads, dk, dv))
    history = np.zeros_like(conv)

    for token in ids:
        emb = bf16(pack.q8("text/token_embedding", row=token)[0])
        wide = np.tile(emb, (cfg["hc_count"], 1))
        attn_in, attn_inj = attn(wide)
        staged = {key: bf16(proj[key] @ attn_in) for key in proj if key != "output"}
        log_decay = -np.exp(a_log) * np.logaddexp(0.0, staged["a_projection"] + dt_bias)
        beta = sigmoid(staged["b_projection"])
        qkv = np.concatenate([staged[k] for k in ("query", "key", "value")])
        history[:-1] = history[1:].copy()
        history[-1] = qkv
        total = np.einsum("tc,tc->c", history, conv)
        activated = bf16(total * sigmoid(total))
        q, k, v = np.split(activated, (q_heads * dk, 2 * q_heads * dk))
        v = v.reshape(v_heads, dv)
        normalized = []
        for features in (q, k):
            features = features.reshape(q_heads, dk)
            inv = np.reciprocal(np.sqrt(np.einsum("hd,hd->h", features, features) + 1e-6))
            normalized.append(np.repeat(features * inv[:, None], v_heads // q_heads, axis=0))
        q, k = normalized
        state *= np.exp(log_decay)[:, None, None]
        delta = beta[:, None] * (v - np.einsum("hi,hij->hj", k, state))
        state += np.einsum("hi,hj->hij", k, delta)
        recurrent = bf16(np.einsum("hi,hij->hj", q, state) / np.sqrt(dk))
        gated = bf16(rms(recurrent, cfg["rms_norm_eps"]) * gdn_norm *
                     sigmoid(staged["z"]).reshape(v_heads, dv))
        output = bf16(proj["output"] @ gated.ravel())
        wide = bf16(wide + np.outer(attn_inj, output))
        ffn_in, ffn_inj = ffn(wide)
        yield {"embedding": emb, "attention_input": attn_in, "attention_inject": attn_inj,
               "gdn_qkv": qkv, "gdn_convolution": activated, "gdn_decay": log_decay, "gdn_beta": beta,
               "gdn_z": staged["z"], "gdn_state_l2": np.linalg.norm(state),
               "gdn_recurrent": recurrent.ravel(), "gdn_gated": gated.ravel(), "gdn_output": output,
               "attention_residual": wide.ravel(), "ffn_input": ffn_in, "ffn_inject": ffn_inj}


def compare(expected, actual):
    stats = {}
    for key in expected[0]:
        ref = np.asarray([token[key] for token in expected], dtype=np.float64)
        observed = np.asarray([token[key] for token in actual], dtype=np.float32).astype(np.float64)
        if ref.shape != observed.shape or not np.isfinite(observed).all():
            raise ValueError(f"invalid C++ output shape or value for {key}")
        difference = observed - ref
        l2 = np.linalg.norm(ref)
        stats[key] = {"values": ref.size, "max_abs": float(np.max(np.abs(difference))),
                      "relative_l2": float(np.linalg.norm(difference) / l2 if l2 else np.linalg.norm(difference)),
                      "ref_fp32_sha256": hashlib.sha256(ref.astype("<f4").tobytes()).hexdigest()}
    return stats


def compare_complete_block(pack_path, expected, actual, positions):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from engine.tests.qwen4_experts_oracle import Pack, reference

    result = {}
    for index in positions:
        if not 0 <= index < len(expected):
            raise ValueError(f"position {index} outside trace")
        start = expected[index]
        observed = actual[index]
        with ExitStack() as stack:
            moe = reference(Pack(pack_path, stack), 0, start["ffn_input"])
        hidden = start["embedding"].size
        wide = start["attention_residual"].reshape(-1, hidden)
        final = bf16(wide + np.outer(start["ffn_inject"], moe["output"])).ravel()
        keys = ("logits", "shared_logit", "shared_weight", "output")
        ref = {key: moe[key] for key in keys} | {"block_output": final}
        got = {key: observed["moe"][key] for key in keys} | {"block_output": observed["block_output"]}
        got_ids = observed["moe"]["expert_ids"]
        result[str(index)] = {"expert_ids_cpp": got_ids, "expert_ids_oracle": moe["expert_ids"],
                              "expert_overlap": len(set(got_ids) & set(moe["expert_ids"])),
                              "comparison": compare([ref], [got])}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("trace", type=Path, nargs="?")
    parser.add_argument("--prompt")
    parser.add_argument("--moe-positions", type=int, nargs="+",
                        help="Compare the full block at selected positions of a block-forward trace.")
    args = parser.parse_args()
    run = json.loads(args.trace.read_text()) if args.trace else None
    if not run and args.prompt is None:
        parser.error("supply a trace or --prompt")
    if args.moe_positions and not run:
        parser.error("--moe-positions requires a block-forward trace")
    with args.pack.open("rb") as file:
        pack = Feyd89(file)
        result = {"artifact_id": pack.artifact.hex(), "directory_sha256": pack.header_sha256}
        if args.prompt is not None:
            from tokenizers import Tokenizer
            resource = pack.tokenizer_resource()
            ids = Tokenizer.from_str(resource.decode()).encode(args.prompt, add_special_tokens=False).ids
            result["prompt"] = args.prompt
            result["tokenizer_sha256"] = hashlib.sha256(resource).hexdigest()
        else:
            ids = run["token_ids"]
        result["token_ids"] = ids
        if run:
            if ids != run["token_ids"] or len(ids) != len(run["tokens"]) or not ids:
                raise ValueError("trace and oracle token sequences must match")
            expected = list(evaluate(pack, ids))
            result["comparison"] = compare(expected, run["tokens"])
            if args.moe_positions:
                result["complete_block"] = compare_complete_block(args.pack, expected, run["tokens"],
                                                                  args.moe_positions)
    print(json.dumps(result, indent=2, allow_nan=False))
    if run and (result["comparison"]["embedding"]["max_abs"] != 0 or
                any(item["relative_l2"] > 0.02 for item in result["comparison"].values())):
        raise SystemExit("oracle tolerance exceeded")
    if any(item["expert_overlap"] != len(item["expert_ids_oracle"]) or
           item["comparison"]["block_output"]["relative_l2"] > 0.02
           for item in result.get("complete_block", {}).values()):
        raise SystemExit("complete block oracle tolerance exceeded")


if __name__ == "__main__":
    main()
