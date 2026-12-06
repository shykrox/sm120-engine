#!/usr/bin/env python3
"""Compare the same binary's CPU-mode traces on the two qualification environments."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(path.read_text())


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def vector_delta(host, image):
    lhs = np.asarray(host, dtype=np.float32)
    rhs = np.asarray(image, dtype=np.float32)
    if lhs.shape != rhs.shape or not np.isfinite(lhs).all() or not np.isfinite(rhs).all():
        raise ValueError("incompatible CPU mode traces")
    delta = rhs.astype(np.float64) - lhs
    denominator = np.linalg.norm(lhs)
    return {
        "values_changed": int(np.count_nonzero(lhs != rhs)),
        "reference_l2": float(denominator),
        "relative_l2": float(np.linalg.norm(delta) / denominator) if denominator else None,
        "max_abs": float(np.abs(delta).max()),
    }


def fields(host, image):
    if host.keys() != image.keys():
        raise ValueError("different field names in trace")
    delta = {}
    for key in host:
        if isinstance(host[key], dict):
            delta.update({f"{key}.{name}": value for name, value in fields(host[key], image[key]).items()})
        elif host[key] != image[key]:
            if isinstance(host[key], list):
                delta[key] = vector_delta(host[key], image[key])
            else:
                delta[key] = {"host": host[key], "image": image[key]}
    return delta


def compare_logits(traces, token_ids):
    all_logits = {}
    top = {}
    logit_hash = {}
    for mode in ("native", "fp64_log1p"):
        for env in ("fedora", "cuda"):
            name = f"forward-{env}" if mode == "native" else f"forward-fp64-log1p-{env}"
            run = load(traces / f"{name}.json")
            if run["token_ids"] != token_ids or run["backend"] != "cpu":
                raise ValueError("different history or backend in the logits comparison")
            values = np.asarray(run["last_logits"], dtype="<f4")
            key = f"{mode}_{env}"
            all_logits[key] = values
            order = np.argsort(-values, kind="stable")[:2]
            top[key] = [{"id": int(index), "score": float(values[index])} for index in order]
            logit_hash[key] = hashlib.sha256(values.tobytes()).hexdigest()
    reference = all_logits["native_fedora"]
    return {
        "count": len(reference), "sha256_f32": logit_hash, "top2": top,
        "vs_unmodified_fedora": {key: vector_delta(values, reference) for key, values in all_logits.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("m11_binary", type=Path)
    parser.add_argument("boundary_probe", type=Path)
    parser.add_argument("traces", type=Path)
    parser.add_argument("log1p_shim", type=Path)
    args = parser.parse_args()
    pairs = {}
    hashes = {}
    for name in ("graph", "block0", "decay"):
        paths = [args.traces / f"{name}-{env}.json" for env in ("fedora", "cuda")]
        hashes[name] = {env: file_hash(path) for env, path in zip(("fedora", "cuda"), paths, strict=True)}
        pairs[name] = list(map(load, paths))

    graph_host, graph_image = pairs["graph"]
    block_host, block_image = pairs["block0"]
    token_ids = graph_host["token_ids"]
    if any(item["token_ids"] != token_ids for item in (graph_image, block_host, block_image)):
        raise ValueError("different histories across runs")

    routing = []
    for host, image in zip(graph_host["evidence"], graph_image["evidence"], strict=True):
        if (host["position"], host["layer"]) != (image["position"], image["layer"]):
            raise ValueError("different token or layer in CPU traces")
        if host["experts"] != image["experts"]:
            routing.append({
                "position": host["position"], "layer": host["layer"],
                "host": host["experts"], "image": image["experts"],
                "order_only": set(host["experts"]) == set(image["experts"]),
                "host_margin": host["router_margin"], "image_margin": image["router_margin"],
            })
    decay_changes = []
    for host, image in zip(*pairs["decay"], strict=True):
        if host["head"] != image["head"]:
            raise ValueError("different GDN head in decay traces")
        delta = fields(host, image)
        if delta:
            decay_changes.append({"head": host["head"], "differences": delta})

    hashes["graph_fp64_log1p"] = {
        env: file_hash(args.traces / f"graph-fp64-log1p-{env}.json") for env in ("fedora", "cuda")
    }
    print(json.dumps({
        "m11_binary_sha256": file_hash(args.m11_binary),
        "boundary_probe_sha256": file_hash(args.boundary_probe),
        "log1p_shim_sha256": file_hash(args.log1p_shim),
        "trace_sha256": hashes,
        "token_ids": token_ids,
        "block0_differences": [fields(host, image) for host, image in
                               zip(block_host["tokens"], block_image["tokens"], strict=True)],
        "block0_first_position_decay_changes": decay_changes,
        "routing_changes": routing,
        "logits": compare_logits(args.traces, token_ids),
        "last_position_residuals": [vector_delta(host, image) for host, image in
                                    zip(graph_host["last_position_layers"],
                                        graph_image["last_position_layers"], strict=True)],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
