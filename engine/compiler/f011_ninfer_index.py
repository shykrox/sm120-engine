#!/usr/bin/env python3
"""Compile and verify the SM120 native view index of an existing NInfer v3 pack."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from contextlib import ExitStack, closing
import hashlib
import json
from math import gcd
import os
from pathlib import Path
import re
import stat
import struct
import sys


HEADER = struct.Struct("<8sQ16s")
U64_MAX = (1 << 64) - 1
DIRECTORY_LIMIT = 100_000_000
RECORD_LIMIT = 1024 * 1024
HASH_CHUNK = 8 * 1024 * 1024
PAGE = 4096
PLANE_ALIGNMENT = 256
TERMS = ("gate", "up", "down")
SURROGATE = re.compile(r"[\uD800-\uDFFF]")


def uint(value, label, minimum=0):
    if type(value) is not int or not minimum <= value <= U64_MAX:
        raise ValueError(f"{label} must be a u64 >= {minimum}")
    return value


def checked(value):
    if value > U64_MAX:
        raise ValueError("NInfer geometry overflow")
    return value


def align(value, alignment):
    return checked(value + (-value) % alignment)


def product(dims):
    total = 1
    for dim in dims:
        total = checked(total * uint(dim, "shape dimension", 1))
    return total


def name(value):
    if not isinstance(value, str) or not value or any(ord(char) < 32 for char in value):
        raise ValueError("invalid NInfer name")
    reject_surrogates(value)
    return value


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate NInfer directory key {key}")
        result[key] = value
    return result


def invalid_constant(value):
    raise ValueError(f"invalid NInfer JSON value {value}")


def reject_surrogates(value):
    if isinstance(value, str):
        if SURROGATE.search(value):
            raise ValueError("unpaired surrogate in NInfer metadata or file name")
    elif isinstance(value, dict):
        for key, child in value.items():
            reject_surrogates(key)
            reject_surrogates(child)
    elif isinstance(value, list):
        for child in value:
            reject_surrogates(child)


def read_header(source):
    raw = source.read(HEADER.size)
    if len(raw) != HEADER.size:
        raise ValueError("short NInfer file header")
    return HEADER.unpack(raw)


def signature(status):
    return (status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns)


class Pack:
    def __init__(self, path, stack):
        entry = path.resolve(strict=True)
        self.parts = []
        self.sources = []
        self.ends = []
        self.total = 0
        primary, primary_status = self.open_part(entry, stack)
        magic, length, artifact = read_header(primary)
        if magic != b"NINFER\0\3" or not 0 < length <= DIRECTORY_LIMIT:
            raise ValueError("invalid NInfer v3 entry header")
        raw = primary.read(length)
        if len(raw) != length:
            raise ValueError("short NInfer directory")
        try:
            self.directory = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields,
                                        parse_constant=invalid_constant)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"NInfer directory must be UTF-8 JSON: {error}") from error
        reject_surrogates(self.directory)
        self.directory_sha = hashlib.sha256(raw).hexdigest()
        self.directory_bytes = length
        self.artifact = artifact.hex()
        files = self.directory["files"]
        if not isinstance(files, list) or not files or files[0]["path"] is not None:
            raise ValueError("invalid NInfer file list")
        seen_files = set()
        for ordinal, record in enumerate(files):
            if ordinal:
                leaf = name(record["path"])
                if leaf in {".", ".."} or "/" in leaf or "\\" in leaf:
                    raise ValueError("unsafe NInfer continuation path")
                path = entry.with_name(leaf)
                if path.resolve(strict=True).parent != entry.parent:
                    raise ValueError("NInfer continuation path escapes pack directory")
                source, status = self.open_part(path, stack)
                if read_header(source) != (b"NINPRT\0\3", ordinal, artifact):
                    raise ValueError("NInfer continuation header does not match entry")
                offset = PAGE
            else:
                path, source, status = entry, primary, primary_status
                offset = align(HEADER.size + length, PAGE)
            identity = (status.st_dev, status.st_ino)
            count = uint(record["payload_bytes"], "part payload bytes", 1)
            if identity in seen_files:
                raise ValueError("NInfer part must be a distinct regular file")
            if checked(offset + count) != status.st_size:
                raise ValueError("NInfer part size differs from directory")
            seen_files.add(identity)
            self.parts.append({"type": "part", "ordinal": ordinal, "name": name(path.name),
                               "file_bytes": status.st_size, "payload_offset": offset,
                               "payload_bytes": count, "logical_offset": self.total})
            self.sources.append((path, source, signature(status)))
            self.total = checked(self.total + count)
            self.ends.append(self.total)

    @staticmethod
    def open_part(path, stack):
        if not path.is_file():
            raise ValueError(f"NInfer part must be a regular file: {path.name}")
        source = stack.enter_context(path.open("rb"))
        status = os.fstat(source.fileno())
        if not stat.S_ISREG(status.st_mode):
            raise ValueError(f"NInfer part must be a regular file: {path.name}")
        return source, status

    def sha_parts(self):
        for part, (_, source, _) in zip(self.parts, self.sources):
            source.seek(0)
            digest = hashlib.sha256()
            remaining = part["file_bytes"]
            while remaining:
                block = source.read(min(remaining, HASH_CHUNK))
                if not block:
                    raise ValueError("NInfer part was truncated during verification")
                digest.update(block)
                remaining -= len(block)
            yield {**part, "sha256": digest.hexdigest()}

    def check_unchanged(self):
        for path, source, original in self.sources:
            if signature(os.fstat(source.fileno())) != original or signature(path.stat()) != original:
                raise ValueError(f"NInfer part changed during index traversal: {path.name}")

    def spans(self, start, count):
        end = checked(start + count)
        if end > self.total:
            raise ValueError("NInfer range outside multipart payload")
        spans = []
        ordinal = bisect_right(self.ends, start)
        while start < end:
            part = self.parts[ordinal]
            stop = min(end, self.ends[ordinal])
            spans.append([ordinal, part["payload_offset"] + start - part["logical_offset"], stop - start])
            start = stop
            ordinal += 1
        return spans

    def plane(self, obj, offset, count):
        if checked(offset + count) > obj["bytes"]:
            raise ValueError(f"plane outside parent object {obj['id']}")
        spans = self.spans(obj["payload_offset"] + offset, count)
        alignment = gcd(PAGE, *(span[1] for span in spans))
        return [offset, count, alignment, spans]


def geometry(descriptor, shape, elements):
    """Return plane offsets, lengths and byte strides for contiguous row views."""
    format, layout = descriptor["format"], descriptor["layout"]
    if layout == "contiguous_le_v1" and format in {"bf16", "fp32"}:
        stride = 2 if format == "bf16" else 4
        return {"data": (0, checked(elements * stride), stride)}
    if len(shape) != 2:
        raise ValueError(f"expected rank-two tensor {descriptor['id']}")
    rows, width = shape
    if layout == "row_split_k128_v1" and format == "q8_g32_fp16":
        padded = align(width, 128)
        codes, scales = checked(rows * padded), padded // 16
        return {"codes": (0, codes, padded), "scales": (align(codes, PLANE_ALIGNMENT), rows * scales, scales)}
    if layout == "row_split_k128_v1" and format == "q6_g64_fp16":
        padded = align(width, 128)
        low_stride, high_stride, scale_stride = padded // 2, padded // 4, padded // 32
        low, high, scales = checked(rows * low_stride), checked(rows * high_stride), checked(rows * scale_stride)
        high_start = align(low, PLANE_ALIGNMENT)
        scales_start = checked(high_start + align(high, PLANE_ALIGNMENT))
        return {"low_codes": (0, low, low_stride), "high_codes": (high_start, high, high_stride),
                "scales": (scales_start, scales, scale_stride)}
    if layout == "row_scale_v1" and format == "fp8_e4m3fn_row_bf16":
        return {"codes": (0, elements, width), "scales": (align(elements, PLANE_ALIGNMENT), rows * 2, 2)}
    if layout == "block_scale_k16_m128x4_v1" and format == "nvfp4":
        divisors = uint(descriptor.get("divisors", 1), "NVFP4 divisors", 1)
        if width % 64 or rows % divisors or rows // divisors % 128:
            raise ValueError(f"invalid NVFP4 geometry {descriptor['id']}")
        codes, scales = elements // 2, elements // 16
        scale_start = align(codes, PLANE_ALIGNMENT)
        return {"codes": (0, codes, width // 2), "scales": (scale_start, scales, width // 16),
                "divisors": (checked(scale_start + scales), checked(divisors * 4), 4)}
    raise ValueError(f"unsupported NInfer format/layout for {descriptor['id']}: {format}/{layout}")


def objects(pack):
    result = {}
    for source in pack.directory["objects"]:
        id = name(source["id"])
        if id in result:
            raise ValueError(f"duplicate object {id}")
        start = uint(source["offset"], "object offset")
        count = uint(source["bytes"], "object bytes", 1)
        record = {"type": "object", "id": id, "kind": source["kind"], "payload_offset": start,
                  "bytes": count, "spans": pack.spans(start, count)}
        if source["kind"] == "resource" and source["encoding"] == "raw_bytes_v1":
            record["encoding"] = source["encoding"]
            result[id] = (record, None, None)
            continue
        if source["kind"] != "tensor":
            raise ValueError(f"unsupported NInfer object kind {id}")
        if start % PLANE_ALIGNMENT:
            raise ValueError(f"invalid tensor alignment {id}")
        shape = source["shape"]
        if not isinstance(shape, list) or len(shape) > 8:
            raise ValueError(f"invalid tensor shape {id}")
        elements = product(shape)
        planes = geometry(source, shape, elements)
        if max(checked(offset + size) for offset, size, _ in planes.values()) != count:
            raise ValueError(f"NInfer plane geometry differs from object bytes {id}")
        record.update(shape=shape, format=source["format"], layout=source["layout"],
                      planes={key: pack.plane(record, offset, size) for key, (offset, size, _) in planes.items()})
        if source["format"] == "nvfp4":
            record["divisor_count"] = source.get("divisors", 1)
        result[id] = (record, elements, planes)
    previous_end = 0
    for record, _, _ in sorted(result.values(), key=lambda item: item[0]["payload_offset"]):
        if record["payload_offset"] < previous_end:
            raise ValueError(f"overlapping NInfer object {record['id']}")
        previous_end = record["payload_offset"] + record["bytes"]
    return result


def binding_parts(binding):
    if set(binding) == {"object"}:
        return [binding]
    if set(binding) == {"parts"} and isinstance(binding["parts"], list) and binding["parts"]:
        return binding["parts"]
    raise ValueError("invalid NInfer binding")


def view(pack, tensors, part, binding):
    if set(part) not in ({"object"}, {"object", "range"}):
        raise ValueError(f"invalid NInfer binding part: {binding}")
    obj, elements, planes = tensors[name(part["object"])]
    if planes is None:
        raise ValueError(f"binding {binding} is not a tensor")
    start, stop = part.get("range", [0, elements])
    start, stop = uint(start, "view start"), uint(stop, "view end", 1)
    if not start < stop <= elements:
        raise ValueError(f"NInfer view range outside {obj['id']}: {binding}")
    result = {"object": obj["id"], "elements": [start, stop]}
    if obj["layout"] == "contiguous_le_v1":
        first, end = start, stop
    else:
        rows, width = obj["shape"]
        if start % width or stop % width:
            raise ValueError(f"NInfer view does not start and end on a row boundary: {binding}")
        first, end = start // width, stop // width
        if obj["format"] == "nvfp4":
            rows_per_divisor = rows // obj["divisor_count"]
            if first % rows_per_divisor or end % rows_per_divisor:
                raise ValueError(f"NInfer NVFP4 view does not cover complete divisors: {binding}")
            result["divisors"] = [first // rows_per_divisor, end // rows_per_divisor]
    result["planes"] = {}
    for key, (offset, _, stride) in planes.items():
        lo, hi = result["divisors"] if key == "divisors" else (first, end)
        result["planes"][key] = pack.plane(obj, offset + lo * stride, (hi - lo) * stride)
    return result


def profiles(pack, tensors):
    source = pack.directory
    config = source["components"]["text"]["config"]
    if config["model_type"] != "qwen4_exp_text":
        raise ValueError("placement profiles require Qwen4Exp text")
    layers, experts, hidden, middle, vocab = (
        uint(config[key], key, 1) for key in ("num_hidden_layers", "num_experts", "hidden_size",
                                              "moe_intermediate_size", "vocab_size"))
    bindings = source["bindings"]
    if layers * experts * len(TERMS) > len(bindings):
        raise ValueError("missing Qwen4 text expert bindings")
    placement = {"type": "profile", "name": "f009-layer-parity", "status": "reference-placement",
                 "host_streamed": [],
                 "ranks": [{"rank": rank, "layers": list(range(rank, layers, 2)), "routed_bytes": 0,
                            "q6_head_rows": rows} for rank, rows in enumerate(([0, vocab // 2], [vocab // 2, vocab]))]}
    ep2 = {"type": "profile", "name": "ep2-contiguous", "status": "experimental-routed-weights-plan",
           "ranks": [{"rank": rank, "expert_range": interval, "routed_bytes": 0}
                     for rank, interval in enumerate(([0, experts // 2], [experts // 2, experts]))]}
    head, = binding_parts(bindings["text/output_head"])
    head_object = tensors[head["object"]][0]
    if "range" in head or head_object.get("format") != "q6_g64_fp16" or head_object["shape"] != [vocab, hidden]:
        raise ValueError("F009 placement requires an unsliced Q6 output head")
    for rank in placement["ranks"]:
        first, end = rank["q6_head_rows"]
        rank["q6_head_bytes"] = (end - first) * sum(v[2] for v in tensors[head["object"]][2].values())
    owners = {}
    for layer in range(layers):
        base = f"text/layers/{layer}"
        table = f"{base}/ple/table"
        if table in bindings:
            table_part, = binding_parts(bindings[table])
            obj = tensors[table_part["object"]][0]
            if "range" in table_part or obj.get("format") != "fp8_e4m3fn_row_bf16":
                raise ValueError("F009 placement requires an unsliced FP8 PLE table")
            placement["host_streamed"].append({"binding": table, "bytes": obj["bytes"]})
        coverage = defaultdict(list)
        for expert in range(experts):
            for term in TERMS:
                key = f"{base}/moe/experts/{expert}/{term}"
                part, = binding_parts(bindings[key])
                projection = view(pack, tensors, part, key)
                obj = tensors[projection["object"]][0]
                rows, width = (hidden, middle) if term == "down" else (middle, hidden)
                start, stop = projection["elements"]
                if (obj.get("format") != "nvfp4" or obj["shape"][1] != width or stop - start != rows * width
                        or projection["divisors"][1] - projection["divisors"][0] != 1):
                    raise ValueError(f"invalid routed NVFP4 geometry {key}")
                coverage[obj["id"]].append((start, stop))
                ep2["ranks"][int(expert >= experts // 2)]["routed_bytes"] += sum(
                    plane[1] for plane in projection["planes"].values())
        for id, spans in coverage.items():
            obj, elements, _ = tensors[id]
            if id in owners:
                raise ValueError(f"NVFP4 bank {id} assigned to multiple layers")
            owners[id] = layer
            end = 0
            for start, stop in sorted(spans):
                if start != end:
                    raise ValueError(f"NVFP4 bank {id} has a coverage gap or overlap")
                end = stop
            if end != elements:
                raise ValueError(f"NVFP4 bank {id} is not fully covered")
            placement["ranks"][layer % 2]["routed_bytes"] += obj["bytes"]
    return placement, ep2


def records(entry, revision):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("checkpoint revision must be a lowercase 40-hex commit")
    with ExitStack() as stack:
        pack = Pack(entry, stack)
        source = pack.directory
        tensors = objects(pack)
        placement = profiles(pack, tensors)
        yield {"type": "native-index", "version": 1, "byte_order": "little", "source": {
            "format": "NInfer", "version": 3, "revision": revision, "artifact_id": pack.artifact,
            "name": name(source["metadata"]["name"]), "directory_sha256": pack.directory_sha,
            "directory_bytes": pack.directory_bytes, "parts": len(pack.parts), "payload_bytes": pack.total,
        }}
        yield from pack.sha_parts()
        yield from (tensors[id][0] for id in sorted(tensors))
        for key, binding in sorted(source["bindings"].items()):
            yield {"type": "binding", "name": name(key), "views": [
                view(pack, tensors, part, key) for part in binding_parts(binding)]}
        for key, component in sorted(source["components"].items()):
            for id in component.get("resources", {}).values():
                if tensors[id][0]["kind"] != "resource":
                    raise ValueError(f"component resource is not a resource: {id}")
            if "target" in component and component["target"] not in source["components"]:
                raise ValueError(f"unknown component target for {key}")
            yield {"type": "component", "name": name(key), "descriptor": component}
        for use in source["uses"]:
            if use["parameter"] not in source["bindings"]:
                raise ValueError(f"unknown use parameter {use['parameter']}")
            for key, auxiliary in use.get("auxiliaries", {}).items():
                view(pack, tensors, auxiliary, key)
            yield {"type": "use", "descriptor": use}
        yield from placement
        pack.check_unchanged()


def lines(entry, revision):
    for record in records(entry, revision):
        line = (json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")
        if len(line) > RECORD_LIMIT:
            raise ValueError("oversized F011 index record")
        yield line


def verify(entry, index, revision):
    with index.open("rb") as actual, closing(lines(entry, revision)) as expected_lines:
        for number, expected in enumerate(expected_lines, 1):
            if actual.readline(len(expected) + 1) != expected:
                raise ValueError(f"index record {number} differs from NInfer source or requested revision")
        if actual.read(1):
            raise ValueError("unexpected trailing index record")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, help="immutable 40-hex checkpoint revision")
    commands = parser.add_subparsers(dest="command", required=True)
    compile_command = commands.add_parser("compile", help="write deterministic JSON Lines to stdout")
    compile_command.add_argument("pack", type=Path)
    verify_command = commands.add_parser("verify", help="rehash source files and compare all index records")
    verify_command.add_argument("pack", type=Path)
    verify_command.add_argument("index", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "compile":
            for line in lines(args.pack, args.revision):
                sys.stdout.buffer.write(line)
        else:
            verify(args.pack, args.index, args.revision)
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
        parser.exit(1, f"NInfer index: {error}\n")


if __name__ == "__main__":
    main()
