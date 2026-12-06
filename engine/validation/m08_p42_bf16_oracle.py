"""Score explicit full histories against the local official BF16 checkpoint."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, local_files_only=True, trust_remote_code=False,
        dtype=torch.float32, attn_implementation="eager", low_cpu_mem_usage=True).eval()
    with torch.inference_mode():
        for case in cases:
            name, ids, boundary = case["name"], case["ids"], case["prefill"]
            if Path(name).name != name or not 1 <= boundary < len(ids):
                raise ValueError(f"invalid forced case {name}")
            scores = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, boundary - 1:]
            if not torch.isfinite(scores).all():
                raise ValueError(f"nonfinite logits in {name}")
            steps = scores.tolist()
            with (args.output / f"{name}.bf16-oracle.json").open("x") as output:
                json.dump({"input_ids": ids, "prefill_tokens": boundary, "generated_ids": [],
                           "prefill_logits": steps[0], "decode_logits": steps[1:]}, output, allow_nan=False)


if __name__ == "__main__":
    main()
