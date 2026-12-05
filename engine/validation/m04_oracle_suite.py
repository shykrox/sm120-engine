"""Generate frozen CPU oracle traces for the short evaluation prompts."""
import json
from pathlib import Path
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(4)
model_path, suite_path = sys.argv[1:3]
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path, local_files_only=True, trust_remote_code=False,
    dtype=torch.float32, attn_implementation="eager").eval()
suite = json.loads(Path(suite_path).read_text())
results = []
with torch.inference_mode():
    for item in suite:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": item["prompt"]}], tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=False)
        inputs = torch.tensor([prompt])
        generated = []
        cache = None
        trace = []
        for _ in range(item["generate"]):
            result = model(input_ids=inputs, past_key_values=cache, use_cache=True)
            logits = result.logits[0, -1]
            trace.append(logits.tolist())
            token = int(logits.argmax())
            generated.append(token)
            if token in (151643, 151645):
                break
            inputs = torch.tensor([[token]])
            cache = result.past_key_values
        results.append({**item, "input_ids": prompt, "generated_ids": generated,
                        "text": tokenizer.decode(generated, skip_special_tokens=True),
                        "prefill_logits": trace[0], "decode_logits": trace[1:]})
print(json.dumps(results, ensure_ascii=False, allow_nan=False))
