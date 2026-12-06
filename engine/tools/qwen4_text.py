"""Run a raw text completion using the tokenizer embedded in an NInfer pack."""

import argparse
import json
from pathlib import Path
import subprocess

from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--keep-logits", action="store_true")
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("--tokens must be positive")

    binary, pack = str(args.binary.resolve()), str(args.pack.resolve())
    tokenizer_json = subprocess.check_output([binary, "tokenizer-json", pack], text=True)
    tokenizer = Tokenizer.from_str(tokenizer_json)
    ids = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    if not ids:
        parser.error("prompt produced no token IDs")

    result = json.loads(subprocess.check_output(
        [binary, "generate", pack, str(args.tokens), *map(str, ids)], text=True,
    ))
    result["prompt"] = args.prompt
    result["completion"] = tokenizer.decode(result["generated_ids"], skip_special_tokens=False)
    if not args.keep_logits:
        result.pop("last_logits")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
