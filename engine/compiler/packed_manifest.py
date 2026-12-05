"""Seal or verify named, prepacked Qwen3 matrices for the SM120 reference backend."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
PIN = ROOT / "reports" / "mission-03" / "qwen-source.json"
FORMAT = "sm120-p41"
HEADER = struct.Struct("<8sQQf")

def shapes(config):
    hidden = config["hidden_size"]
    query = config["num_attention_heads"] * config["head_dim"]
    kv = config["num_key_value_heads"] * config["head_dim"]
    ff = config["intermediate_size"]
    if config["tie_word_embeddings"]:
        raise ValueError("Packed v1 requires an untied head")
    for layer in range(config["num_hidden_layers"]):
        base = f"model.layers.{layer}."
        for name, n, k in (("self_attn.q_proj", query, hidden), ("self_attn.k_proj", kv, hidden),
                           ("self_attn.v_proj", kv, hidden), ("self_attn.o_proj", hidden, query),
                           ("mlp.gate_proj", ff, hidden), ("mlp.up_proj", ff, hidden),
                           ("mlp.down_proj", hidden, ff)):
            yield base+name+".weight", n, k
    yield "lm_head.weight", config["vocab_size"], hidden

def inventory(directory):
    config = json.loads((ROOT / "design/mission-02/qwen3-reference.json").read_text())["config"]
    entries = {}
    seen = {p.name for p in directory.glob("*.p4")}
    for name, rows, width in shapes(config):
        path = directory / (name + ".p4")
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing regular tensor: {path.name}")
        payload = rows * width // 2
        scales = ((rows + 127) // 128) * (width // 64) * 512
        if path.stat().st_size != HEADER.size + payload + scales:
            raise ValueError(f"Length mismatch: {path.name}")
        with path.open("rb") as stream:
            raw_header = stream.read(HEADER.size)
            magic, n, k, scale = HEADER.unpack(raw_header)
            if (magic, n, k) != (b"SM120P41", rows, width) or not math.isfinite(scale) or scale <= 0:
                raise ValueError(f"Header mismatch: {path.name}")
            digest = hashlib.sha256(raw_header)
            for block in iter(lambda: stream.read(2**20), b""):
                digest.update(block)
        entries[name] = {"shape": [rows, width], "tensor_scale": scale,
                         "payload_bytes": payload, "scales_bytes": scales,
                         "sha256": digest.hexdigest()}
        seen.remove(path.name)
    if seen:
        raise ValueError(f"Unexpected tensors: {sorted(seen)}")
    return entries

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seal", action="store_true", help="create a manifest for a successful compiler run")
    args = parser.parse_args()
    start = time.monotonic()
    record = {"format": FORMAT, "checkpoint": json.loads(PIN.read_text())["revision"],
              "layout": "E2M1-low-nibble-first;UE4M3-128x64-vector16",
              "tensors": inventory(args.directory)}
    path = args.directory / "manifest.json"
    if args.seal:
        with path.open("x") as stream:
            json.dump(record, stream, indent=2)
            stream.write("\n")
    else:
        with path.open() as stream:
            expected = json.load(stream)
        if expected != record:
            sys.exit("Packed manifest does not match data or the official tensor layout")
    print(json.dumps({"format": FORMAT, "tensors": len(record["tensors"]),
                      "bytes": sum(x["payload_bytes"]+x["scales_bytes"]+HEADER.size
                                   for x in record["tensors"].values()),
                      "seconds": time.monotonic()-start}))

if __name__ == "__main__":
    main()
