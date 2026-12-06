"""Write reproducible compact Qwen4 generation and head comparisons."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

import numpy as np
from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("artifacts", type=Path)
    args = parser.parse_args()
    base = args.artifacts

    def load(name):
        return json.loads((base / (name + ".json")).read_text())

    tokenizer = Tokenizer.from_str(subprocess.check_output(
        [args.binary, "tokenizer-json", args.pack], text=True,
    ))
    generation = {}
    for name in ("generate-1", "generate-8", "generate-32", "hybrid-mono", "hybrid-dual", "hybrid-gdn", "hybrid-ops"):
        result = load(name)
        logits = np.asarray(result.pop("last_logits"), dtype="<f4")
        result["logits_sha256"] = hashlib.sha256(logits.tobytes()).hexdigest()
        result["completion"] = tokenizer.decode(result["generated_ids"], skip_special_tokens=False)
        if result["decode_ms"]:
            result["decode_median_ms"] = statistics.median(result["decode_ms"])
        generation[name] = result

    match = {}
    names = ("forced-cpu-11", "forced-cpu-cuda-host-11", "forced-cpu-cuda-image-11", "forced-dual-11", "forced-ops-11")
    vectors = {name: np.asarray(load(name)["last_logits"], dtype="<f4") for name in names}
    vectors["capy"] = np.load(base / "capy-second/logits/p000010.npy", allow_pickle=False)

    def compare(first, second):
        a, b = vectors[first].astype(np.float64), vectors[second].astype(np.float64)
        difference = a - b
        return {"max_abs": float(np.max(np.abs(difference))), "rms": float(np.sqrt(np.mean(difference ** 2))),
                "relative_l2": float(np.linalg.norm(difference) / np.linalg.norm(b)),
                "changed": int(np.count_nonzero(difference))}

    for name, logits in vectors.items():
        limit = tokenizer.get_vocab_size(with_added_tokens=True)
        order = np.argsort(-logits[:limit], kind="stable")[:5]
        match[name] = {"top5": [[int(i), float(logits[i])] for i in order],
                       "margin": float(logits[order[0]] - logits[order[1]]),
                       "logits_sha256": hashlib.sha256(logits.tobytes()).hexdigest()}

    result = {
        "generation": generation,
        "raw_text_prompts": [json.loads(row) for row in (base / "text-prompts.jsonl").read_text().splitlines()],
        "capy_comparison": load("capy-tp2"),
        "forced_next_token": {"input_ids": load("forced-cpu-11")["token_ids"], "heads": match,
                              "same_binary_host_vs_image": compare(names[1], names[2]),
                              "same_image_cpu_vs_gpu": compare(names[2], names[3]),
                              "host_cpu_vs_capy": compare(names[0], "capy"),
                              "hybrid_dual_head_vs_full_ops": compare(names[3], names[4])},
        "cpu_binary_control": {"standalone_vs_cuda_binary_on_host": compare(names[0], names[1])},
        "dual_gdn_same_logits": load("hybrid-dual")["last_logits"] == load("hybrid-gdn")["last_logits"],
        "mono_dual_same_logits": load("hybrid-mono")["last_logits"] == load("hybrid-dual")["last_logits"],
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
