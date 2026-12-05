"""Prepare the pinned ARC-Challenge validation slice without running a model."""
import hashlib
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq
from transformers import AutoTokenizer

PIN = "210d026faf9955653af8916fad021475a3f00453"
SHA256 = "395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05"


def main():
    source, checkpoint = map(Path, sys.argv[1:3])
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA256:
        raise ValueError("unexpected ARC validation bytes")
    rows = pq.read_table(source).to_pylist()
    rows.sort(key=lambda row: hashlib.sha256(("m06-arc-v1/" + row["id"]).encode()).digest())
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    cases = []
    for row in rows[:16]:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        choices = "\n".join(f"{label}. {text}" for label, text in zip(labels, texts, strict=True))
        prompt = f'{row["question"]}\n{choices}\nRespond with only FINAL: followed by the answer label.'
        tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=False)
        cases.append({"id": row["id"], "labels": labels, "answer": row["answerKey"], "input_ids": tokens})
    print(json.dumps({"pin": PIN, "source_sha256": SHA256, "split": "validation", "cases": cases}, indent=2))


if __name__ == "__main__":
    main()
