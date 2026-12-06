"""Compare the F007 direct MoE and EP2 on the same Qwen4 binary and inputs."""
import argparse
import json
from pathlib import Path
import statistics
import struct
import subprocess
import sys

RUNNER = Path(__file__).resolve().parents[1] / "mission-12/run_profile.py"
MODES = ("generate-f007-device-direct", "generate-f008-ep2")


def run(binary, pack, output, mode, context, chunk, tokens, timeout):
    with output.with_suffix(".json").open("x") as stdout, output.with_suffix(".stderr").open("x") as stderr:
        subprocess.run(
            [sys.executable, "-B", str(RUNNER), str(binary), str(pack), str(output), "--mode", mode,
             "--context", str(context), "--prefill-chunk", str(chunk), "--tokens", str(tokens),
             "--timeout", str(timeout)],
            stdout=stdout, stderr=stderr, check=True,
        )
    result = json.loads(output.with_suffix(".json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    if not manifest["container_removed"] or manifest["returncode"] != 0:
        raise ValueError(f"{output}: GPU cleanup or execution verification failed")
    return result, manifest


def bitwise_logits(left, right):
    if len(left) != 248320 or len(right) != len(left):
        raise ValueError("unexpected Feyd89 vocabulary size")
    return all(struct.pack("<f", a) == struct.pack("<f", b) for a, b in zip(left, right))


def record_pair(base, candidate, base_manifest, ep_manifest, tokens):
    if (base_manifest["binary_sha256"] != ep_manifest["binary_sha256"] or base["token_ids"] != candidate["token_ids"]
            or base["layers_executed"] != candidate["layers_executed"]
            or base["generated_ids"] != candidate["generated_ids"]
            or not bitwise_logits(base["last_logits"], candidate["last_logits"])):
        raise ValueError("Feyd89 binary, history, layer counts, generated IDs or logits differ")
    if len(base["decode_ms"]) != tokens - 1 or len(candidate["decode_ms"]) != tokens - 1:
        raise ValueError("one of the runs stopped early")
    for left, right in zip(base["expert_traffic_by_rank"], candidate["expert_traffic_by_rank"], strict=True):
        if left["resident_bytes"] != right["resident_bytes"] or right["resident_bytes"] != 9059758080:
            raise ValueError("candidate bank residency differs from F007")
        if right["load_weight_h2d_bytes"] != right["resident_bytes"] or right["weight_h2d_bytes"] != 0:
            raise ValueError("candidate duplicates or streams expert weights")
        for field, width in (("ep_activation_p2p_bytes", 4096), ("ep_routing_p2p_bytes", 32),
                             ("ep_output_p2p_bytes", 65536)):
            if right[field] != width * right["routed_layers"]:
                raise ValueError(f"traffic counter disagrees with routed layer count: {field}")
    return {
        "input_ids": base["token_ids"],
        "generated_ids": base["generated_ids"],
        "identical_fp32_logits": len(base["last_logits"]),
        "binary_sha256": base_manifest["binary_sha256"],
        "runs": {
            name: {key: run[key] for key in ("prefill_ms", "load_ms", "decode_ms", "expert_traffic_by_rank")}
            for name, run in (("direct", base), ("ep2", candidate))
        },
        "peak_device_memory_mib": {
            name: [max(int(sample["gpu"][rank]["memory.used [MiB]"]) for sample in manifest["samples"])
                   for rank in range(len(manifest["samples"][0]["gpu"]))]
            for name, manifest in (("direct", base_manifest), ("ep2", ep_manifest))
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--context", type=int, default=10)
    parser.add_argument("--chunk", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()
    if args.repetitions < 1 or args.tokens < 2:
        parser.error("repetitions must be positive and tokens must be at least two")
    binary, pack = [path.resolve(strict=True) for path in (args.binary, args.pack)]
    output = args.output.resolve()
    output.mkdir()
    pairs = []
    for pair in range(1, args.repetitions + 1):
        order = MODES if pair % 2 else MODES[::-1]
        measured = {}
        for mode in order:
            measured[mode] = run(binary, pack, output / f"{mode}-{pair}", mode, args.context,
                                 args.chunk, args.tokens, args.timeout)
        base, base_manifest = measured[MODES[0]]
        candidate, ep_manifest = measured[MODES[1]]
        pairs.append(record_pair(base, candidate, base_manifest, ep_manifest, args.tokens))
    summary = {
        "context": args.context,
        "chunk": args.chunk,
        "decode_median_ms": {
            mode: statistics.median(statistics.median(pair["runs"][mode]["decode_ms"]) for pair in pairs)
            for mode in ("direct", "ep2")
        },
        "pairs": pairs,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["decode_median_ms"]))


if __name__ == "__main__":
    main()
