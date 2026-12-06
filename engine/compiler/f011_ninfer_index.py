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


def execution_record(kind, **fields):
    return {"type": "execution-plan", "version": 1, "kind": kind,
            "profile": "f009-layer-parity", **fields}


def q8_decode_plan(pack, tensors, layer, prefix, terms, columns, positions):
    bindings = pack.directory["bindings"]
    plan = execution_record("q8-fused-decode", layer=layer, rank=layer % 2, positions=positions)
    if not 2 <= len(terms) <= 8 or columns not in (512, 2048):
        return {**plan, "status": "unavailable", "reason": "unsupported resident fused Q8 group size or width"}
    matrices, intervals = [], defaultdict(list)
    device_bytes = {"codes": 0, "scales_fp16": 0, "inputs_fp32": 0, "outputs_fp32": 0}
    blocks = 0
    for role, expected_rows in terms:
        key = f"text/layers/{layer}/{prefix}/{role}"
        parts = binding_parts(bindings[key]) if key in bindings else []
        if len(parts) != 1:
            return {**plan, "status": "unavailable", "reason": f"expected one view for {key}"}
        descriptor = tensors[parts[0]["object"]][0]
        projection = view(pack, tensors, parts[0], key)
        start, stop = projection["elements"]
        if (descriptor.get("format") != "q8_g32_fp16" or descriptor["shape"][1] != columns
                or not 1 <= expected_rows <= 262144 or stop - start != expected_rows * columns):
            return {**plan, "status": "unavailable", "reason": f"unsupported fused Q8 geometry for {key}"}
        ranges = intervals[projection["object"]]
        if any(start < high and low < stop for low, high in ranges):
            return {**plan, "status": "unavailable", "reason": f"overlapping source views for {key}"}
        ranges.append((start, stop))
        warps = 8
        if columns == 2048 and expected_rows <= 512:
            warps = 1 if expected_rows <= 128 else 4
        count = (expected_rows + warps - 1) // warps
        matrices.append({"binding": key, "rows": expected_rows, "row_warps": warps,
                         "first_block": blocks, "block_count": count})
        blocks += count
        device_bytes["codes"] += projection["planes"]["codes"][1]
        device_bytes["scales_fp16"] += projection["planes"]["scales"][1]
        device_bytes["inputs_fp32"] += columns * 4
        device_bytes["outputs_fp32"] += expected_rows * 4
    return {**plan, "status": "geometry-validated", "input_columns": columns, "matrices": matrices,
            "launch": {"blocks": blocks, "threads_per_block": 256}, "device_buffer_bytes": device_bytes,
            "build_flags": ["SM120_F008_Q8_KERNEL", "SM120_F011_Q8_GROUP"],
            "runtime_checks": ["same_cuda_device", "input_ready_event", "input_output_disjoint",
                               "distinct_matrix_instances"]}


def q8_decode_plans(pack, tensors, config):
    def dimension(key, maximum):
        value = uint(config[key], key, 1)
        if value > maximum:
            raise ValueError(f"unsupported Qwen4 dimension {key}")
        return value

    types = config.get("layer_types")
    if not isinstance(types, list) or len(types) != config["num_hidden_layers"]:
        yield execution_record("q8-fused-decode", status="unavailable", reason="missing Qwen4 layer types")
        return
    for layer, kind in enumerate(types):
        try:
            context = dimension("max_position_embeddings", 1 << 24)
            columns = config["hidden_size"]

            if kind == "linear_attention":
                key_heads = dimension("linear_num_key_heads", 64)
                value_heads = dimension("linear_num_value_heads", 64)
                key_rows = key_heads * dimension("linear_key_head_dim", 256)
                value_rows = value_heads * dimension("linear_value_head_dim", 256)
                if value_heads % key_heads:
                    raise ValueError("unsupported GDN head geometry")
                terms = (("a_projection", value_heads), ("b_projection", value_heads),
                         ("query", key_rows), ("key", key_rows), ("value", value_rows), ("z", value_rows))
                yield q8_decode_plan(pack, tensors, layer, "gdn", terms, columns, [0, context])
            elif kind == "full_attention":
                heads = dimension("num_attention_heads", 64)
                kv_heads = dimension("num_key_value_heads", 64)
                head_dim = dimension("head_dim", 256)
                index_dim = dimension("indexer_head_dim", 256)
                index_query_rows = dimension("indexer_n_heads", 16) * index_dim
                block = dimension("indexer_compress_ratio", 4)
                budget = dimension("indexer_budget", 1 << 24)
                if (heads % kv_heads or block != 4 or budget % block or dimension("indexer_kv_heads", 1) != 1
                        or config.get("output_gate_type") != "sigmoid"):
                    raise ValueError("unsupported QSA head, gate or indexer geometry")
                q_rows = heads * head_dim
                kv_rows = kv_heads * head_dim
                terms = (("query", q_rows), ("key", kv_rows), ("value", kv_rows),
                         ("gate", q_rows), ("indexer_key", index_dim))
                sparse = min(context, budget + block - 1)
                yield q8_decode_plan(pack, tensors, layer, "attention", terms, columns, [0, sparse])
                if sparse < context:
                    yield q8_decode_plan(pack, tensors, layer, "attention", (*terms, ("indexer_query", index_query_rows)),
                                         columns, [sparse, context])
            else:
                raise ValueError("unsupported Qwen4 layer type")
        except (KeyError, ValueError) as error:
            yield execution_record("q8-fused-decode", layer=layer, rank=layer % 2, status="unavailable",
                                   reason=str(error))


def moe_decode_plans(config, placement):
    experts, top_k = config["num_experts"], config.get("num_experts_per_tok")
    if type(top_k) is not int or not 0 < top_k <= min(32, experts) or experts > 256:
        yield execution_record("moe-routed-decode", status="unavailable", reason="unsupported CUDA routing capacity")
        return
    hidden, intermediate = config["hidden_size"], config["moe_intermediate_size"]
    for rank in placement["ranks"]:
        if not rank["layers"]:
            continue
        matrix_count = checked(len(rank["layers"]) * experts * len(TERMS))
        device_bytes = {
            "token_status": 4,
            "shared_activation_fp32": checked(hidden * 4),
            "routed_request": checked(top_k * 8 + hidden * 2),
            "matrix_offsets": checked(matrix_count * 3 * 8),
            "sigmoid_lut_fp32": 65536 * 4,
            "projection_scratch_fp32": checked(top_k * max(2 * intermediate, hidden) * 4),
            "swiglu_scratch_bf16": checked(top_k * intermediate * 2),
        }
        yield execution_record(
            "moe-routed-decode", rank=rank["rank"], layers=rank["layers"], status="bounds-only",
            max_selected_experts=top_k, max_projections_per_token=top_k * len(TERMS),
            projected_terms=list(TERMS), matrix_count=matrix_count, device_buffer_bytes=device_bytes,
            matrix_offsets_per_layer=[layer_slot * experts * len(TERMS) for layer_slot in range(len(rank["layers"]))],
            grid_w4a16={"gate_up": [(intermediate + 7) // 8, 2 * top_k], "down": [(hidden + 7) // 8, top_k],
                         "swiglu": [(top_k * intermediate + 255) // 256], "aggregate": [(hidden + 255) // 256],
                         "threads_per_block": 256})


def records(entry, revision, *, execution_plans=False):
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
        if execution_plans:
            config = source["components"]["text"]["config"]
            yield from q8_decode_plans(pack, tensors, config)
            yield from moe_decode_plans(config, placement[0])
        pack.check_unchanged()


def lines(entry, revision, *, execution_plans=False):
    for record in records(entry, revision, execution_plans=execution_plans):
        line = (json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")
        if len(line) > RECORD_LIMIT:
            raise ValueError("oversized F011 index record")
        yield line


def verify(entry, index, revision, *, execution_plans=False):
    with index.open("rb") as actual, closing(lines(entry, revision, execution_plans=execution_plans)) as expected_lines:
        for number, expected in enumerate(expected_lines, 1):
            if actual.readline(len(expected) + 1) != expected:
                raise ValueError(f"index record {number} differs from NInfer source or requested revision")
        if actual.read(1):
            raise ValueError("unexpected trailing index record")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, help="immutable 40-hex checkpoint revision")
    parser.add_argument("--execution-plans", action="store_true", help="include partial F009-placement CUDA decode plans")
    commands = parser.add_subparsers(dest="command", required=True)
    compile_command = commands.add_parser("compile", help="write deterministic JSON Lines to stdout")
    compile_command.add_argument("pack", type=Path)
    verify_command = commands.add_parser("verify", help="rehash source files and compare all index records")
    verify_command.add_argument("pack", type=Path)
    verify_command.add_argument("index", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "compile":
            for line in lines(args.pack, args.revision, execution_plans=args.execution_plans):
                sys.stdout.buffer.write(line)
        else:
            verify(args.pack, args.index, args.revision, execution_plans=args.execution_plans)
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
        parser.exit(1, f"NInfer index: {error}\n")


if __name__ == "__main__":
    main()
