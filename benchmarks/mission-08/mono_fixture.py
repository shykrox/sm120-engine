"""Create a tiny deterministic Qwen-shaped BF16 checkpoint for placement tests."""
import argparse
import json
from math import prod
from pathlib import Path
from random import Random
import struct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    args = parser.parse_args()
    output = args.checkpoint_root / "Qwen3-8B"
    output.mkdir(parents=True)
    config = dict(model_type="qwen3", hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                  vocab_size=64, max_position_embeddings=32, tie_word_embeddings=False)
    (output / "config.json").write_text(json.dumps(config) + "\n")
    header, data = {}, bytearray()
    rng = Random(802)

    def tensor(name, shape, norm=False):
        first = len(data)
        for _ in range(prod(shape)):
            value = 1.0 if norm else rng.randint(-16, 16) / 128
            data.extend(struct.pack("<I", struct.unpack("<I", struct.pack("<f", value))[0])[2:])
        header[name] = dict(dtype="BF16", shape=shape, data_offsets=[first, len(data)])

    tensor("model.embed_tokens.weight", [64, 32])
    tensor("lm_head.weight", [64, 32])
    tensor("model.norm.weight", [32], norm=True)
    for layer in range(2):
        prefix = f"model.layers.{layer}."
        for name, shape in (
            ("input_layernorm", [32]), ("post_attention_layernorm", [32]),
            ("self_attn.q_norm", [8]), ("self_attn.k_norm", [8]),
        ):
            tensor(prefix + name + ".weight", shape, norm=True)
        for name, shape in (
            ("self_attn.q_proj", [32, 32]), ("self_attn.k_proj", [16, 32]),
            ("self_attn.v_proj", [16, 32]), ("self_attn.o_proj", [32, 32]),
            ("mlp.gate_proj", [64, 32]), ("mlp.up_proj", [64, 32]),
            ("mlp.down_proj", [32, 64]),
        ):
            tensor(prefix + name + ".weight", shape)
    metadata = json.dumps(header, separators=(",", ":")).encode()
    metadata += b" " * (-len(metadata) % 8)
    (output / "model.safetensors").write_bytes(struct.pack("<Q", len(metadata)) + metadata + data)


if __name__ == "__main__":
    main()
