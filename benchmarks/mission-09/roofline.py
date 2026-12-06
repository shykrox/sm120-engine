"""Derive logical Qwen4 traffic floors from the local conversion metadata."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("conversion", type=Path)
    args = parser.parse_args()
    metadata = json.loads(args.conversion.read_text())
    text = metadata["components"]["text"]["config"]
    shape = next(method["shape"] for method in metadata["methods"]
                 if any(path.endswith("/ple/table") for path in method["parameters"]))
    layers = text["num_hidden_layers"]
    selected = text["num_experts_per_tok"]
    hidden = text["hidden_size"]
    width = text["moe_intermediate_size"]
    active = layers * selected * 3 * hidden * width
    heads = text["num_key_value_heads"]
    head_size = text["head_dim"]
    full = text["layer_types"].count("full_attention")
    ple_rows = (text["ngram_size"] - 1) * text["heads_per_ngram"]
    print(json.dumps({
        "evidence": "analytical from checkpoint conversion manifest, not runtime counters",
        "layers": layers,
        "full_attention_layers": full,
        "routed_experts": text["num_experts"],
        "experts_per_token": selected,
        "routed_active_matrix_parameters": active,
        "routed_flops_per_token_excluding_elementwise": 2 * active,
        "routed_code_bytes_without_cache_reuse": active // 2,
        "routed_k16_scale_bytes_without_cache_reuse": active // 16,
        "ple_table_code_and_scale_bytes_floor": shape[0] * (shape[1] + 2),
        "ple_lookup_rows_per_token": ple_rows,
        "ple_lookup_code_and_scale_bytes_floor": ple_rows * (shape[1] + 2),
        "full_attention_kv_payload_bytes_per_token_int8": full * heads * head_size * 2,
        "full_attention_kv_payload_bytes_per_token_bf16": full * heads * head_size * 4,
    }, indent=2))


if __name__ == "__main__":
    main()
