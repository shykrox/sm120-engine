"""Prepare, validate, run or compare the instrumented Basalt DFlash2 witness."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
from uuid import uuid4


IMAGE = "b3ae9b9d93659c74aa2280ed6a1df0b83e65bc6dcc6434f3ace6a4634dbf64d6"
BASALT_COMMIT = "4b9700c3a438f5de12df57c228c42c9e7a12bd21"
WIDTH = 2048
ROWS = 8
LAYERS = 5
VOCAB = 248320


def trace_data(path):
    contents = path.read_bytes()
    marker = b"F023C_ORACLE_JSON="
    matches = re.findall(rb"actual Qwen4 target taps DFlash2 prefix=(\d+) anchor=(\d+)", contents)
    if len(matches) != 1 or contents.count(marker) != 1:
        raise ValueError("expected one F023C1 witness and one oracle dump")
    position, anchor = map(int, matches[0])
    if not 0 < position <= 2048 or not 0 <= anchor < VOCAB:
        raise ValueError("unsupported prefix position or anchor")
    dump = json.loads(contents.split(marker, 1)[1].splitlines()[0])
    return anchor, position, dump


def expand_bf16(words, count):
    if len(words) != count or any(type(word) is not int or not 0 <= word <= 65535 for word in words):
        raise ValueError(f"expected {count} BF16 words")
    return struct.pack(f"<{count}I", *(word << 16 for word in words))


def write_new(path, data):
    with path.open("xb") as stream:
        stream.write(data)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(trace, destination, force_kv=False):
    anchor, position, dump = trace_data(trace)
    taps = expand_bf16(dump["features"], position * LAYERS * WIDTH) if not force_kv else b""
    anchor_embedding = expand_bf16(dump["anchor_embedding"], WIDTH)
    mask_embedding = expand_bf16(dump["mask_embedding"], WIDTH)
    inputs = {
        "embeddings.f32": anchor_embedding + mask_embedding * (ROWS - 1),
        "context_pos3.i32": struct.pack(f"<{position * 3}i", *(p for p in range(position) for _ in range(3))),
        "draft_pos3.i32": struct.pack(f"<{ROWS * 3}i", *(p for p in range(position, position + ROWS) for _ in range(3))),
    }
    if not force_kv: inputs['taps.f32'] = taps
    if force_kv:
        kv = dump.get("prefix_kv_fp16")
        if not isinstance(kv, list) or len(kv) != LAYERS * 2 * position * 256 or any(type(x) is not int or not 0 <= x <= 65535 for x in kv):
            raise ValueError("missing or invalid FP16 prefix cache")
        ring = bytearray(LAYERS * 2 * 2112 * 256 * 2)
        for layer in range(LAYERS):
            for kind in range(2):
                start = (layer * 2 + kind) * position * 256
                offset = (layer * 2 + kind) * 2112 * 256 * 2
                ring[offset:offset + position * 512] = struct.pack(f'<{position * 256}H', *kv[start:start + position * 256])
        inputs['kv.fp16'] = bytes(ring)
    destination.mkdir()
    for name, payload in inputs.items():
        write_new(destination / name, payload)
    metadata = {
        "basalt_commit": BASALT_COMMIT, "anchor": anchor, "position": position,
        "trace_sha256": digest(trace), "precision": "BF16 witness bits widened exactly to FP32",
        "sha256": {name: hashlib.sha256(payload).hexdigest() for name, payload in inputs.items()},
    }
    write_new(destination / "metadata.json", (json.dumps(metadata, indent=2) + "\n").encode())
    print(f"fixture prepared for anchor={anchor}, position={position}")


def run_command(args, cuda):
    binary = args.binary.resolve(strict=True)
    pack = args.pack.resolve(strict=True)
    fixture = args.fixture.resolve(strict=True)
    destination = args.output.resolve()
    if destination.exists() or not destination.parent.is_dir():
        raise ValueError("output must be a new directory with an existing parent")
    meta = json.loads((fixture / "metadata.json").read_bytes())
    if meta["basalt_commit"] != BASALT_COMMIT:
        raise ValueError("unexpected Basalt commit in fixture metadata")
    for name, expected in meta["sha256"].items():
        if digest(fixture / name) != expected:
            raise ValueError(f"input checksum mismatch: {name}")
    name = "f023c1b-basalt-" + uuid4().hex[:12]
    command = [
        "podman", "run", "--rm", "--name", name, "--pull=never", "--network=none", "--read-only",
        "--cap-drop=ALL", "--security-opt=no-new-privileges", "--security-opt=label=disable",
        *(["--device", f"nvidia.com/gpu={args.gpu}"] if cuda else
          ["--env", "NVIDIA_VISIBLE_DEVICES=void", "--env", "CUDA_VISIBLE_DEVICES="]),
        "-v", f"{binary}:/basalt-fixture:ro", "-v", f"{pack}:/model.basalt:ro",
        "-v", f"{fixture}:/fixture:ro", "-v", f"{destination.parent}:/results:{'rw' if cuda else 'ro'}",
        "--entrypoint", "/basalt-fixture", IMAGE, "/model.basalt", "/fixture",
        f"/results/{destination.name}", str(meta["anchor"]), str(meta["position"]),
        *([] if cuda else ["--validate-only"]),
    ]
    if not cuda:
        return subprocess.run(command, timeout=60, check=False).returncode
    manifest = args.manifest.resolve()
    if manifest.exists() or args.timeout <= 0:
        raise ValueError("manifest must be new and timeout positive")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mission-06"))
    from run_sglang import run_guarded
    status = run_guarded(command, name, manifest, timeout_seconds=args.timeout)
    record = json.loads(manifest.read_text())
    record.update({
        "basalt_commit": BASALT_COMMIT, "binary_sha256": digest(binary), "fixture": meta,
        "imposed_optional_tensors": {name: digest(fixture / name) for name in ("kv.fp16", "head_logits.f32")
                                     if (fixture / name).is_file()},
    })
    manifest.write_text(json.dumps(record, indent=2) + "\n")
    return status


def bf16_words(path, count):
    payload = path.read_bytes()
    if path.suffix == ".bf16":
        return struct.unpack(f"<{count}H", payload)
    values = struct.unpack(f"<{count}I", payload)
    return tuple(((v + 0x7fff + ((v >> 16) & 1)) >> 16) & 0xffff for v in values)


def statistics(observed, expected):
    actual = struct.unpack(f"<{len(observed)}f", expand_bf16(observed, len(expected)))
    reference = struct.unpack(f"<{len(expected)}f", expand_bf16(expected, len(expected)))
    if not all(map(math.isfinite, actual + reference)):
        raise ValueError("nonfinite activation in trace")
    errors = [abs(a - b) for a, b in zip(actual, reference, strict=True)]
    return {
        "bit_equal": sum(a == b for a, b in zip(observed, expected, strict=True)),
        "elements": len(expected), "max_abs": max(errors),
        "relative_l2": math.sqrt(math.fsum(e * e for e in errors)) /
        max(math.sqrt(math.fsum(a * a for a in actual)), 1e-30),
    }


def compare(trace, output, report):
    anchor, position, dump = trace_data(trace)
    block_size = ROWS * WIDTH
    refs = dump["all_layer_stages"]
    if len(refs) != LAYERS * 8 * block_size:
        raise ValueError("unexpected layer traces")
    names = ("attn_norm_packed.bf16", "attn_conv.bf16", "q.f32", "attention.bf16",
             "mlp_norm_packed.bf16", "mlp_conv.bf16", "mlp_output.f32")
    records = []
    for layer in range(LAYERS):
        for stage, name in enumerate((*names, "next_attention_or_final_norm")):
            start = (layer * 8 + stage) * block_size
            count = block_size
            if stage != 7:
                path = output / f"layer{layer}_{name}"
            elif layer + 1 < LAYERS:
                path = output / f"layer{layer + 1}_attn_norm_packed.bf16"
            else:
                path = output / "final_norm_packed.bf16"
                start += WIDTH
                count -= WIDTH
            records.append({"layer": layer, "stage": name, "file": path.name,
                            **statistics(bf16_words(path, count), refs[start:start + count])})
    result = {"anchor": anchor, "position": position, "basalt_commit": BASALT_COMMIT,
              "comparison": "both observations in BF16, relative L2 denominator is Basalt", "stages": records}
    write_new(report, (json.dumps(result, indent=2) + "\n").encode())
    for item in records:
        print(f"{item['layer']} {item['stage']:<28} {item['relative_l2']:.6g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("trace", type=Path)
    p.add_argument("fixture", type=Path)
    p.add_argument("--force-kv", action="store_true", help="inject the observed SM120 prefix cache")
    for action in ("validate", "run"):
        p = commands.add_parser(action)
        for name in ("binary", "pack", "fixture", "output"):
            p.add_argument(name, type=Path)
        if action == "run":
            p.add_argument("manifest", type=Path)
            p.add_argument("--gpu", type=int, choices=(0, 1), default=0)
            p.add_argument("--timeout", type=int, default=120)
    p = commands.add_parser("compare")
    for name in ("trace", "output", "report"):
        p.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.trace, args.fixture, args.force_kv)
    elif args.action == "compare":
        compare(args.trace, args.output, args.report)
    else:
        return run_command(args, args.action == "run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
