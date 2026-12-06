"""Measure selective reads of the local Qwen4 NInfer n-gram table."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from itertools import accumulate
import json
from math import isqrt
import os
from pathlib import Path
import struct
from time import perf_counter_ns

MASK = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15


def splitmix(value):
    value = (value + GAMMA) & MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
    return value ^ (value >> 31)


def row_queries(config, tokens):
    ngram = config["ngram_size"]
    heads = config["heads_per_ngram"]
    eos = config["eos_token_id"]
    vocab = config["vocab_size"]
    if any(not 0 <= token < vocab for token in tokens):
        raise ValueError("ID outside the model vocabulary")
    bound = max(1, ((1 << 63) - 1) // vocab // 2)
    multipliers = [2 * (splitmix(config["seed"] + (i + 1) * GAMMA) % bound) + 1
                   for i in range(ngram)]
    moduli = []
    candidate = config["ngram_vocab_size_base"]
    while len(moduli) < (ngram - 1) * heads:
        if candidate > 1 and all(candidate % d for d in range(2, isqrt(candidate) + 1)):
            moduli.append(candidate)
        candidate += 1
    offsets = list(accumulate([0, *moduli[:-1]]))
    divisor = config["make_ngram_vocab_size_divisible_by"]
    count = (sum(moduli) + divisor - 1) // divisor * divisor

    def rows():
        for position, token in enumerate(tokens):
            mixed = token * multipliers[0]
            closed = False
            result = []
            for back in range(1, ngram):
                previous = tokens[position - back] if position >= back and not closed else eos
                closed |= previous == eos
                mixed ^= previous * multipliers[back]
                for index in range((back - 1) * heads, back * heads):
                    result.append(offsets[index] + mixed % moduli[index])
            yield result

    return count, list(rows())


def probe(pack, tokens, repeats):
    with ExitStack() as stack:
        entry = stack.enter_context(pack.open("rb"))
        header = entry.read(32)
        magic, length = struct.unpack_from("<8sQ", header)
        if magic != b"NINFER\0\3" or not 0 < length < 100_000_000:
            raise ValueError("unsupported NInfer directory")
        directory = json.loads(entry.read(length))
        config = directory["components"]["text"]["config"]
        layer, = config["ple_layer_ids"]
        table_id = directory["bindings"][f"text/layers/{layer - 1}/ple/table"]["object"]
        table, = [obj for obj in directory["objects"] if obj["id"] == table_id]
        rows, width = table["shape"]
        plane = (rows * width + 255) // 256 * 256
        if (table["format"], table["layout"], table["bytes"]) != (
            "fp8_e4m3fn_row_bf16", "row_scale_v1", plane + 2 * rows
        ):
            raise ValueError("unexpected PLE representation")
        expected, queries = row_queries(config, tokens)
        if expected != rows:
            raise ValueError("hash table geometry differs from payload")
        parts = []
        for index, record in enumerate(directory["files"]):
            if index:
                part_path = pack.parent / record["path"]
                if part_path.resolve().parent != pack.resolve().parent:
                    raise ValueError("sidecar must reside beside checkpoint")
                part = stack.enter_context(part_path.open("rb"))
                expected_header = b"NINPRT\0\3" + struct.pack("<Q", index) + header[16:]
                if part.read(32) != expected_header:
                    raise ValueError("mismatched NInfer sidecar")
                start = 4096
            else:
                part = entry
                start = (32 + length + 4095) // 4096 * 4096
            size = record["payload_bytes"]
            if os.fstat(part.fileno()).st_size != start + size:
                raise ValueError("incorrect NInfer payload length")
            parts.append((part.fileno(), start, size))
        pages = set()
        page_size = os.sysconf("SC_PAGE_SIZE")

        def read(offset, length):
            data = bytearray()
            for rank, (fd, start, size) in enumerate(parts):
                if offset < size:
                    take = min(length, size - offset)
                    address = start + offset
                    segment = os.pread(fd, take, address)
                    if len(segment) != take:
                        raise ValueError("short payload")
                    data.extend(segment)
                    pages.update((rank, page) for page in
                                 range(address // page_size, (address + take - 1) // page_size + 1))
                    length -= take
                    if not length:
                        return data
                    offset = 0
                else:
                    offset -= size
            raise ValueError("row outside payload")

        results = []
        for _ in range(repeats):
            start = perf_counter_ns()
            digest = sha256()
            for query in queries:
                for row in query:
                    digest.update(read(table["offset"] + row * width, width))
                    digest.update(read(table["offset"] + plane + row * 2, 2))
            results.append({"elapsed_ns": perf_counter_ns() - start, "payload_sha256": digest.hexdigest()})
        return {"pack": pack.name, "layer_zero_based": layer - 1, "shape": table["shape"],
                "format": table["format"], "table_bytes": table["bytes"],
                "logical_bytes_per_token": (width + 2) * len(queries[0]),
                "distinct_rows": len(set(row for query in queries for row in query)),
                "distinct_file_pages": len(pages), "page_size": page_size,
                "tokens": tokens, "rows": queries, "passes": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("tokens", nargs="+", type=int)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least one")
    print(json.dumps(probe(args.pack, args.tokens, args.repeats), indent=2))
