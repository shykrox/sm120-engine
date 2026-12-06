"""Independent PyTorch Qwen forward directly from NVIDIA ModelOpt Safetensors."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import struct
import sys

from safetensors import safe_open
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM


def quantize_activation(inputs, input_scale):
    edges = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.])
    scaled = (inputs.to(torch.bfloat16).float() / input_scale).reshape(*inputs.shape[:-1], -1, 16)
    local = (scaled.abs().amax(dim=-1, keepdim=True) / 6).clamp(max=448).to(torch.float8_e4m3fn)
    decoded_scale = local.float()
    normalized = scaled * torch.where(decoded_scale > 0, decoded_scale.reciprocal(), 0.)
    index = torch.bucketize(normalized.abs(), edges)
    equal_edge = normalized.abs() == edges[index.clamp(max=6)]
    index = index + (equal_edge & (index % 2 == 1))
    return index, normalized, local


def activation_codes(index, normalized):
    codes = index.to(torch.uint8) | (torch.signbit(normalized).to(torch.uint8) << 3)
    return (codes[..., ::2] | (codes[..., 1::2] << 4)).flatten(-2)


def hex_bytes(tensor):
    return tensor.contiguous().view(torch.uint8).numpy().tobytes().hex()


class QuantizedLinear(torch.nn.Module):
    def __init__(self, tensor, name, trace_ids):
        super().__init__()
        self.tensor = tensor
        self.name = name
        self.trace_ids = trace_ids
        self.position = 0

    def forward(self, inputs):
        weight = self.tensor(self.name + ".weight").view(torch.uint8)
        row_scales = self.tensor(self.name + ".weight_scale").float()
        input_scale = self.tensor(self.name + ".input_scale").float().item()
        weight_scale = self.tensor(self.name + ".weight_scale_2").float().item()
        table = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.])
        index, normalized, local = quantize_activation(inputs, input_scale)
        activation = torch.copysign(table[index], normalized) * local.float()
        activation = activation.flatten(-2)
        pieces = []
        for start in range(0, weight.shape[0], 1024):
            chunk = weight[start:start + 1024]
            nibbles = torch.stack((chunk & 15, chunk >> 4), dim=-1).long()
            decoded = table[nibbles].reshape(chunk.shape[0], -1, 16)
            decoded = (decoded * row_scales[start:start + 1024, :, None]).flatten(1)
            pieces.append(torch.nn.functional.linear(activation, decoded))
        alpha = input_scale * weight_scale
        output = (torch.cat(pieces, dim=-1) * alpha).to(torch.bfloat16)
        if self.trace_ids:
            codes = activation_codes(index, normalized)
            for position in range(inputs.shape[1]):
                print(json.dumps({
                    "position": self.position + position, "token": self.trace_ids[self.position + position],
                    "name": self.name + ".weight",
                    "n": output.shape[-1], "k": inputs.shape[-1],
                    "input_f32": hex_bytes(inputs[0, position]),
                    "input_scale_f32": struct.pack("<f", input_scale).hex(),
                    "weight_scale_f32": struct.pack("<f", weight_scale).hex(),
                    "alpha_f32": struct.pack("<f", alpha).hex(),
                    "activation_e2m1": hex_bytes(codes[0, position]),
                    "activation_ue4m3": hex_bytes(local[0, position]),
                    "output_bf16": hex_bytes(output[0, position]),
                }, separators=(",", ":")), file=sys.stderr)
            self.position += inputs.shape[1]
        return output.float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("ids", type=lambda value: list(map(int, value.split(","))))
    parser.add_argument("prefill", type=int)
    parser.add_argument("--incremental", action="store_true")
    parser.add_argument("--trace-projections", action="store_true")
    args = parser.parse_args()
    source, ids, prefill = args.source, args.ids, args.prefill
    if not 1 <= prefill <= len(ids):
        raise ValueError("invalid prefill boundary")
    torch.set_num_threads(4)
    torch.manual_seed(0)
    config = Qwen3Config.from_dict(json.loads((source / "config.json").read_text()))
    config._attn_implementation = "eager"
    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    with ExitStack() as context:
        files = {path: context.enter_context(safe_open(source / path, framework="pt", device="cpu"))
                 for path in set(index.values())}

        def tensor(name):
            return files[index[name]].get_tensor(name)

        with torch.device("meta"):
            model = Qwen3ForCausalLM(config).eval()
        for name, module in list(model.named_modules()):
            if isinstance(module, torch.nn.Linear) and name + ".input_scale" in index:
                parent, _, attribute = name.rpartition(".")
                trace_ids = ids if args.trace_projections else None
                setattr(model.get_submodule(parent), attribute, QuantizedLinear(tensor, name, trace_ids))
        with torch.no_grad():
            for name, _ in list(model.named_parameters()):
                parent, _, attribute = name.rpartition(".")
                setattr(model.get_submodule(parent), attribute, torch.nn.Parameter(tensor(name).float(), requires_grad=False))
            # RoPE's nonpersistent frequencies are created on the meta device above.
            model.model.rotary_emb = type(model.model.rotary_emb)(config=config)
            if args.incremental:
                cache = None
                vectors = []
                for token in ids:
                    result = model(input_ids=torch.tensor([[token]]), past_key_values=cache, use_cache=True)
                    vectors.append(result.logits[0, -1])
                    cache = result.past_key_values
                scores = torch.stack(vectors[prefill - 1:])
            else:
                scores = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, prefill - 1:]
        print(json.dumps({"input_ids": ids, "prefill_tokens": prefill, "generated_ids": scores.argmax(-1).tolist(),
                          "prefill_logits": scores[0].tolist(), "decode_logits": scores[1:].tolist()}, allow_nan=False))


if __name__ == "__main__":
    main()
