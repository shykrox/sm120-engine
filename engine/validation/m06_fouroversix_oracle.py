"""Compare sampled real v1 weights with an independent FP32 Four-over-Six oracle."""

import argparse
import json
import mmap
from pathlib import Path
import random
import struct

import torch
from safetensors import safe_open


HEADER = struct.Struct("<8sQQf")
FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
MIDPOINTS = (FP4[1:] + FP4[:-1]) / 2
TEST_MATRICES = (
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.0.self_attn.k_proj.weight",
    "model.layers.0.self_attn.v_proj.weight",
    "model.layers.0.self_attn.o_proj.weight",
    "model.layers.0.mlp.gate_proj.weight",
    "model.layers.18.mlp.up_proj.weight",
    "model.layers.35.mlp.down_proj.weight",
    "lm_head.weight",
)


def reference(blocks, maximum):
    amax = torch.tensor(maximum, dtype=torch.float32)
    denominator = torch.tensor(1536, dtype=torch.float32)
    enc = denominator / amax
    dec = torch.reciprocal(enc)
    largest = blocks.abs().amax(dim=-1) / torch.tensor(6, dtype=torch.float32) * enc

    def candidate(unrounded):
        factor = unrounded.to(torch.float8_e4m3fn)
        scale = factor.float().unsqueeze(1)
        inverse = torch.where(scale > 0, torch.reciprocal(dec * scale), 0)
        scaled = blocks.abs() * inverse
        idx = torch.searchsorted(MIDPOINTS, scaled).long()
        midpoint = MIDPOINTS[idx.clamp(max=6)]
        idx += (idx % 2 == 1) & (scaled == midpoint)
        restored = FP4[idx] * scale * amax / denominator
        error = (restored - blocks.abs()).square().sum(dim=-1)
        sign = torch.signbit(blocks) & (scale > 0)
        return (idx + 8 * sign).to(torch.uint8), factor.view(torch.uint8), error

    six_codes, six_scales, six_error = candidate(largest)
    four_codes, four_scales, four_error = candidate(largest * 1.5)
    four = four_error < six_error
    codes = torch.where(four[:, None], four_codes, six_codes)
    scales = torch.where(four, four_scales, six_scales)
    return dec.item(), codes, scales, int(four.sum())


def read_pack(directory, name, rows, width, row_ids):
    with (directory / (name + ".p4")).open("rb") as stream, mmap.mmap(
        stream.fileno(), 0, access=mmap.ACCESS_READ
    ) as view:
        magic, pack_rows, pack_width, global_scale = HEADER.unpack_from(view)
        if (magic, pack_rows, pack_width) != (b"SM120P41", rows, width):
            raise ValueError(f"Invalid v1 matrix {name}")
        stride = width // 2
        data = bytearray()
        factors = bytearray()
        for row in row_ids:
            start = HEADER.size + row * stride
            data.extend(view[start:start + stride])
            for tile_col in range(width // 64):
                tile = (row // 128) * (width // 64) + tile_col
                offset = (row % 32) * 16 + (row % 128 // 32) * 4
                start = HEADER.size + rows * stride + tile * 512 + offset
                factors.extend(view[start:start + 4])
    packed = torch.frombuffer(data, dtype=torch.uint8)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(-1, 16)
    return global_scale, codes, torch.frombuffer(factors, dtype=torch.uint8)


def rmse(blocks, codes, factor, scale):
    magnitudes = FP4[(codes & 7).long()]
    signed = torch.where(codes < 8, magnitudes, -magnitudes)
    restored = signed * factor.view(torch.float8_e4m3fn).float()[:, None] * scale
    return (restored - blocks).square().mean().sqrt().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    index = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    rng = random.Random(606)
    results = {}
    for name in TEST_MATRICES:
        with safe_open(args.model / index[name], framework="pt", device="cpu") as shard:
            weight = shard.get_tensor(name)
            rows, width = weight.shape
            row_ids = sorted(set(rng.sample(range(rows), 128)) |
                             {0, 31, 32, 63, 64, 95, 96, 127, 128, rows - 1})
            low, high = torch.aminmax(weight)
            maximum = max(abs(low.item()), abs(high.item()))
            blocks = weight[row_ids].float().reshape(-1, 16)
        pack_scale, pack_codes, pack_factors = read_pack(args.pack, name, rows, width, row_ids)
        base_scale, base_codes, base_factors = read_pack(args.baseline, name, rows, width, row_ids)
        scale, codes, factors, four = reference(blocks, maximum)
        factor_mismatches = pack_factors != factors
        code_mismatches = pack_codes != codes
        different_blocks = factor_mismatches | code_mismatches.any(dim=-1)
        results[name] = {
            "shape": [rows, width], "sample_rows": len(row_ids), "blocks": len(blocks),
            "tensor_amax": maximum, "pack_scale": pack_scale, "oracle_scale": scale,
            "oracle_four_blocks": four, "scale_code_mismatches": int(factor_mismatches.sum()),
            "fp4_code_mismatches": int(code_mismatches.sum()),
            "baseline_weight_rmse": rmse(blocks, base_codes, base_factors, base_scale),
            "adaptive_weight_rmse": rmse(blocks, pack_codes, pack_factors, pack_scale),
        }
        if different_blocks.any():
            first = different_blocks.nonzero()[0].item()
            row, group = divmod(first, width // 16)
            results[name]["first_different_block"] = {
                "row": row_ids[row], "group": group,
                "pack_factor_code": pack_factors[first].item(), "oracle_factor_code": factors[first].item(),
            }
    print(json.dumps({"seed": 606, "torch": torch.__version__, "tensors": results}, indent=2))


if __name__ == "__main__":
    main()
