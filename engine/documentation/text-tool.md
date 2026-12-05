# Qwen3 text utility

`engine/tools/text.py` converts text to Qwen3 token IDs, applies the pinned chat template, decodes IDs, and can pass prompt IDs to `sm120-run`. It reads only the local `config.json`, `tokenizer.json`, and `tokenizer_config.json`, then checks their size and SHA-256 against `design/mission-02/qwen3-reference.json` (Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`). It does not fetch files or enable remote code.

## Commands

Run the utility with a Python environment that already has `transformers` or `tokenizers`. The system Python on Godzilla does not currently have either package; the existing SGLang Python environment provides both. No global installation is needed.

```sh
MODEL=engine/checkpoints/Qwen3-8B

# Plain text encoding; IDs are comma-separated for the runtime.
python3 engine/tools/text.py encode "$MODEL" "Bonjour"

# Chat-template encoding; add a system message or disable thinking as needed.
python3 engine/tools/text.py chat "$MODEL" --system "Réponds brièvement." --message "Bonjour" --no-thinking --json

# Decode IDs. Special tokens are visible by default; --skip-special-tokens hides them.
python3 engine/tools/text.py decode "$MODEL" '151644,872,198,151645'

# End-to-end prompt formatting and runtime invocation.
python3 engine/tools/text.py generate "$MODEL" --message "What is 2+2? Reply with only the digit." --generate 4 --runtime engine/build/sm120-run
```

`encode` does not add special tokens unless `--add-special-tokens` is set. Use `--text` with `generate` for a plain prompt, `--message` for the official chat template, or `--ids` to provide token IDs directly. Repeat `--message` to add user turns. The library's `apply_chat_template` receives `tokenize=True` and `add_generation_prompt=True`; `--thinking` and `--no-thinking` control Qwen3's `enable_thinking` option.

The `generate` command invokes this exact runtime interface:

```text
sm120-run MODEL --ids 1,2 --generate 4 --json
```

It prints the runtime JSON with `generated_ids`, plus `prompt_ids` and decoded `text`. If the runtime returns an ID outside the tokenizer's vocabulary, the tool preserves `generated_ids`, sets `text` to `null`, and reports `decode_error`.

For `encode`, `decode`, and `chat`, no model weights are opened. `generate` delegates inference to `sm120-run`, which loads its model as usual; it does not start a service. If `transformers` is unavailable but `tokenizers` is installed, plain encode/decode remain available, while chat-template commands report that Transformers is required.

When running from a container that mounts `engine` at `/src`, also mount `design/mission-02/qwen3-reference.json` read-only at `/design/mission-02/qwen3-reference.json`; the utility resolves the pin manifest relative to its source path.

## Tests

Pure utility tests use the standard-library `unittest` runner:

```sh
python3 engine/tests/test_text.py -v
```

They cover ID parsing, tokenizer adapters, template arguments, runtime argument construction, JSON validation, and invalid generated IDs. To include real local Qwen3 tokenizer tests, set `QWEN3_MODEL_DIR` and run with an existing Transformers Python environment. Those tests only read the three verified metadata/tokenizer files and use a fake runtime executable; they do not load model weights or contact the network.
