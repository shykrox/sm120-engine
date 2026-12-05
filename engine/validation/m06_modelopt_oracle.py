"""Independent PyTorch Qwen forward directly from NVIDIA ModelOpt Safetensors."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys

from safetensors import safe_open
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM


class QuantizedLinear(torch.nn.Module):
    def __init__(self, tensor, name):
        super().__init__()
        self.tensor = tensor
        self.name = name

    def forward(self, inputs):
        weight = self.tensor(self.name + ".weight").view(torch.uint8)
        row_scales = self.tensor(self.name + ".weight_scale").float()
        input_scale = self.tensor(self.name + ".input_scale").float().item()
        weight_scale = self.tensor(self.name + ".weight_scale_2").float().item()
        table = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.])
        edges = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.])
        scaled = (inputs.to(torch.bfloat16).float() / input_scale).reshape(*inputs.shape[:-1], -1, 16)
        local = (scaled.abs().amax(dim=-1, keepdim=True) / 6).clamp(max=448).to(torch.float8_e4m3fn).float()
        normalized = scaled * torch.where(local > 0, local.reciprocal(), 0.)
        index = torch.bucketize(normalized.abs(), edges)
        equal_edge = normalized.abs() == edges[index.clamp(max=6)]
        index = index + (equal_edge & (index % 2 == 1))
        activation = torch.copysign(table[index], normalized) * local
        activation = activation.flatten(-2)
        pieces = []
        for start in range(0, weight.shape[0], 1024):
            chunk = weight[start:start + 1024]
            nibbles = torch.stack((chunk & 15, chunk >> 4), dim=-1).long()
            decoded = table[nibbles].reshape(chunk.shape[0], -1, 16)
            decoded = (decoded * row_scales[start:start + 1024, :, None]).flatten(1)
            pieces.append(torch.nn.functional.linear(activation, decoded))
        return (torch.cat(pieces, dim=-1) * (input_scale * weight_scale)).to(torch.bfloat16).float()


def main():
    source = Path(sys.argv[1])
    ids = list(map(int, sys.argv[2].split(",")))
    prefill = int(sys.argv[3])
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
                setattr(model.get_submodule(parent), attribute, QuantizedLinear(tensor, name))
        with torch.no_grad():
            for name, _ in list(model.named_parameters()):
                parent, _, attribute = name.rpartition(".")
                setattr(model.get_submodule(parent), attribute, torch.nn.Parameter(tensor(name).float(), requires_grad=False))
            # RoPE's nonpersistent frequencies are created on the meta device above.
            model.model.rotary_emb = type(model.model.rotary_emb)(config=config)
            if sys.argv[4:] == ["--incremental"]:
                cache = None
                vectors = []
                for token in ids:
                    result = model(input_ids=torch.tensor([[token]]), past_key_values=cache, use_cache=True)
                    vectors.append(result.logits[0, -1])
                    cache = result.past_key_values
                scores = torch.stack(vectors[prefill - 1:])
            elif not sys.argv[4:]:
                scores = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, prefill - 1:]
            else:
                raise ValueError("unexpected oracle option")
        print(json.dumps({"input_ids": ids, "prefill_tokens": prefill, "generated_ids": scores.argmax(-1).tolist(),
                          "prefill_logits": scores[0].tolist(), "decode_logits": scores[1:].tolist()}, allow_nan=False))


if __name__ == "__main__":
    main()
