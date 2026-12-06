#!/usr/bin/env python3
"""Inventory unique NInfer v3 objects and estimate Qwen4 resident hybrid memory."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import struct
import sys


MIB = 1024**2
HEADER = struct.Struct("<8sQ16s")
TERMS = ("gate", "up", "down")


def align(value, multiple):
    return -(-value // multiple) * multiple


def read_directory(entry):
    with entry.open("rb") as source:
        magic, length, artifact = HEADER.unpack(source.read(HEADER.size))
        if magic != b"NINFER\0\3" or not 0 < length <= 100_000_000:
            raise ValueError("invalid NInfer v3 entry header")
        raw = source.read(length)
        if len(raw) != length:
            raise ValueError("short NInfer directory")
    directory = json.loads(raw)
    parts = []
    for index, record in enumerate(directory["files"]):
        payload = record["payload_bytes"]
        if index:
            name = record["path"]
            if Path(name).name != name or name in {".", ".."}:
                raise ValueError("unsafe continuation path")
            path = entry.with_name(name)
            with path.open("rb") as part:
                if HEADER.unpack(part.read(HEADER.size)) != (b"NINPRT\0\3", index, artifact):
                    raise ValueError("invalid NInfer continuation header")
            start = 4096
        else:
            path, start = entry, align(HEADER.size + length, 4096)
        size = path.stat().st_size
        if start + payload != size:
            raise ValueError("NInfer part size differs from directory")
        parts.append({"name": path.name, "file_bytes": size, "payload_bytes": payload})
    return directory, hashlib.sha256(raw).hexdigest(), parts


def binding_category(name):
    parts = name.split("/")
    if parts[0] != "text":
        return parts[0], None
    if parts[1] != "layers":
        return parts[1], None
    layer = int(parts[2])
    if parts[3] == "moe":
        return {
            "experts": "routed_experts",
            "router": "router",
            "shared_score": "router",
            "shared": "shared_expert",
        }[parts[4]], layer
    if parts[3:] == ["ple", "table"]:
        return "ple_table", layer
    return parts[3], layer


def object_inventory(directory, payload_bytes):
    objects = {obj["id"]: obj for obj in directory["objects"]}
    if len(objects) != len(directory["objects"]):
        raise ValueError("duplicate NInfer object ID")
    object_categories = defaultdict(set)
    layer_objects = defaultdict(set)
    bindings = directory["bindings"]
    for name, binding in bindings.items():
        category, layer = binding_category(name)
        for part in binding.get("parts", [binding]):
            obj = part["object"]
            object_categories[obj].add(category)
            if layer is not None:
                layer_objects[layer].add(obj)
    for name, component in directory["components"].items():
        for resource in component.get("resources", {}).values():
            object_categories[resource].add(f"{name}_resources")
    for use in directory["uses"]:
        component = use["parameter"].split("/", 1)[0]
        for auxiliary in use.get("auxiliaries", {}).values():
            object_categories[auxiliary["object"]].add(f"{component}_activation_auxiliaries")
    if object_categories.keys() - objects.keys():
        raise ValueError("binding references an unknown object")

    grouped = defaultdict(Counter)
    formats = Counter()
    end = 0
    for obj in sorted(objects.values(), key=lambda item: item["offset"]):
        size = obj["bytes"]
        start = obj["offset"]
        if size < 0 or start < end or start + size > payload_bytes:
            raise ValueError(f"invalid or overlapping object range {obj['id']}")
        end = start + size
        categories = object_categories[obj["id"]]
        text = categories - {"mtp", "vision"}
        category = "+".join(sorted(text or categories)) or "unbound_objects"
        grouped[category]["objects"] += 1
        grouped[category]["bytes"] += size
        formats[obj.get("format", obj["kind"])] += size
    return objects, grouped, formats, layer_objects


def expert_banks(layer, config, bindings, objects):
    hidden = config["hidden_size"]
    intermediate = config["moe_intermediate_size"]
    coverage = defaultdict(list)
    geometry = {}
    for expert in range(config["num_experts"]):
        for term in TERMS:
            key = f"text/layers/{layer}/moe/experts/{expert}/{term}"
            binding = bindings[key]
            part, = binding.get("parts", [binding])
            obj = objects[part["object"]]
            parent_rows, columns = obj["shape"]
            rows, expected_columns = (hidden, intermediate) if term == "down" else (intermediate, hidden)
            start, end = part.get("range", [0, parent_rows * columns])
            divisors = obj.get("divisors", 1)
            if (obj["format"] != "nvfp4" or obj["layout"] != "block_scale_k16_m128x4_v1"
                    or columns != expected_columns or columns % 64 or rows % 128
                    or start < 0 or start % (rows * columns) or end - start != rows * columns
                    or end > parent_rows * columns or divisors * rows != parent_rows):
                raise ValueError(f"invalid routed NVFP4 binding {key}")
            codes = parent_rows * columns // 2
            scales = parent_rows * columns // 16
            pad = align(codes, 256) - codes
            divisor_bytes = 4 * divisors
            if codes + pad + scales + divisor_bytes != obj["bytes"]:
                raise ValueError(f"invalid routed NVFP4 planes {key}")
            coverage[obj["id"]].append((start // columns, end // columns))
            geometry[obj["id"]] = {
                "id": obj["id"], "shape": obj["shape"], "offset": obj["offset"], "bytes": obj["bytes"],
                "codes_bytes": codes, "scales_bytes": scales, "divisors_bytes": divisor_bytes,
                "padding_bytes": pad,
            }
    banks = []
    for obj, spans in coverage.items():
        sorted_spans = sorted(spans)
        if sorted_spans[0][0] != 0 or sorted_spans[-1][1] != geometry[obj]["shape"][0] or any(
                end != following for (_, end), (following, _) in zip(sorted_spans, sorted_spans[1:])):
            raise ValueError(f"routed NVFP4 bank {obj} has gaps or overlapping bindings")
        banks.append(geometry[obj])
    return banks


def hybrid_budget(config, layers, free_mib):
    hidden = config["hidden_size"]
    intermediate = config["moe_intermediate_size"]
    vocab = config["vocab_size"]
    keys = config["linear_num_key_heads"] * config["linear_key_head_dim"]
    value_heads = config["linear_num_value_heads"]
    values = value_heads * config["linear_value_head_dim"]
    gdn = sum(layer["type"] == "linear_attention" for layer in layers)
    qsa = len(layers) - gdn
    ranks = []
    for rank in range(2):
        assigned = [layer for layer in layers if layer["rank"] == rank]
        head_rows = (vocab // 2, vocab - vocab // 2)[rank]
        gdn_blocks = (gdn - rank + 1) // 2
        gdn_state = gdn_blocks * values * config["linear_key_head_dim"] * 4
        gdn_io = gdn_blocks * (2 * keys + 2 * values + 2 * value_heads) * 4
        head_weights = head_rows * hidden * 25 // 32
        expert_io = max(hidden, intermediate) * (2 + 4)
        head_io = (hidden + head_rows) * 4
        expert_weights = sum(layer["routed_nvfp4_bytes"] for layer in assigned)
        minimum = expert_weights + expert_io + head_weights + head_io + gdn_state + gdn_io
        record = {
            "rank": rank, "layers": [layer["layer"] for layer in assigned],
            "resident_expert_banks_bytes": expert_weights, "expert_scratch_bytes": expert_io,
            "q6_head_weights_bytes": head_weights, "q6_head_scratch_bytes": head_io,
            "gdn_state_bytes": gdn_state, "gdn_scratch_bytes": gdn_io,
            "known_cuda_allocation_bytes": minimum,
            "additional_compact_layer_weights_bytes": sum(
                layer["other_compact_layer_bytes"] for layer in assigned
            ),
            "streamed_ple_table_bytes": sum(
                layer["streamed_ple_table_bytes"] for layer in assigned
            ),
        }
        if free_mib:
            record["observed_free_before_bytes"] = free_mib[rank] * MIB
            record["remaining_before_allocator_and_context_overheads_bytes"] = free_mib[rank] * MIB - minimum
        ranks.append(record)

    selected = len(layers) * config["num_experts_per_tok"]
    one_expert_packed = 3 * hidden * intermediate * 9 // 16
    copies = {
        "staging_host_routed_bytes_read": selected * (one_expert_packed + 3 * 4),
        "staging_weight_h2d_bytes": selected * one_expert_packed,
        "resident_host_routed_bytes_read": 0,
        "resident_weight_h2d_bytes": 0,
        "expert_activation_h2d_bytes": selected * (2 * hidden + intermediate) * 2,
        "expert_output_d2h_bytes": selected * (2 * intermediate + hidden) * 4,
    }
    cache = {
        "qsa_layers": qsa,
        "host_kv_payload_bytes_per_token": qsa * config["num_key_value_heads"] * config["head_dim"] * 2 * 4,
        "host_pooled_index_bytes_per_complete_block": qsa * config["indexer_head_dim"] * 4,
        "tokens_per_index_block": config["indexer_compress_ratio"],
        "maximum_configured_context_tokens": config["max_position_embeddings"],
    }
    return ranks, copies, cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--gpu-free-mib", nargs=2, type=int, help="observed free VRAM for ranks 0 and 1")
    args = parser.parse_args()
    directory, directory_sha, parts = read_directory(args.pack)
    config = directory["components"]["text"]["config"]
    if config["model_type"] != "qwen4_exp_text":
        raise ValueError("expected Qwen4Exp text model")
    payload_bytes = sum(part["payload_bytes"] for part in parts)
    objects, categories, formats, layer_objects = object_inventory(directory, payload_bytes)
    layers = []
    for layer in range(config["num_hidden_layers"]):
        banks = expert_banks(layer, config, directory["bindings"], objects)
        other = layer_objects[layer] - {bank["id"] for bank in banks}
        table = directory["bindings"].get(f"text/layers/{layer}/ple/table")
        table_bytes = 0
        if table:
            table_id = table["object"]
            table_bytes = objects[table_id]["bytes"]
            other.remove(table_id)
        layers.append({
            "layer": layer, "rank": layer % 2, "type": config["layer_types"][layer], "banks": banks,
            "routed_nvfp4_bytes": sum(bank["bytes"] for bank in banks),
            "other_compact_layer_bytes": sum(objects[obj]["bytes"] for obj in other),
            "streamed_ple_table_bytes": table_bytes,
        })
    bank_ids = {bank["id"] for layer in layers for bank in layer["banks"]}
    if (len(bank_ids) != sum(len(layer["banks"]) for layer in layers)
            or sum(layer["routed_nvfp4_bytes"] for layer in layers) != categories["routed_experts"]["bytes"]):
        raise ValueError("routed byte totals disagree with the physical objects")
    ranks, copies, cache = hybrid_budget(config, layers, args.gpu_free_mib)
    inventory = {
        "model": directory["metadata"]["name"], "ninfer_directory_sha256": directory_sha, "parts": parts,
        "total_file_bytes": sum(part["file_bytes"] for part in parts), "payload_bytes": payload_bytes,
        "object_bytes": sum(formats.values()), "payload_padding_bytes": payload_bytes - sum(formats.values()),
        "object_groups": dict(sorted(categories.items())), "bytes_by_format": dict(sorted(formats.items())),
        "layer_routed_expert_banks": layers, "hybrid_cuda_budget": ranks,
        "analytical_copies_per_forward_position": copies, "host_qsa_cache_growth": cache,
    }
    json.dump(inventory, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
