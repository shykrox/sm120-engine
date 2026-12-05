"""Offline external CPU oracle for the numerical qualification only."""
import json
import sys
import torch
from transformers import AutoModelForCausalLM

torch.set_num_threads(4)
model = AutoModelForCausalLM.from_pretrained(
    sys.argv[1], local_files_only=True, trust_remote_code=False,
    dtype=torch.float32, attn_implementation="eager").eval()
ids = torch.tensor([[int(x) for x in sys.argv[2].split(",")]])
tokens = []
trace = []
cache = None
with torch.inference_mode():
    for _ in range(int(sys.argv[3])):
        result = model(input_ids=ids, past_key_values=cache, use_cache=True)
        scores = result.logits[0, -1]
        trace.append(scores.tolist())
        token = int(scores.argmax())
        tokens.append(token)
        if token in (151643, 151645):
            break
        cache = result.past_key_values
        ids = torch.tensor([[token]])
print(json.dumps({"generated_ids": tokens, "prefill_logits": trace[0], "decode_logits": trace[1:]}, allow_nan=False))
