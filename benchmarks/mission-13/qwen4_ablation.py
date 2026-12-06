"""Run and compare Qwen4 per-layer traces at identical forced token histories."""

import argparse
import json
from pathlib import Path
import sys
from uuid import uuid4


MODES = ("cpu", "serial", "sgemv", "serial-ple", "sgemv-ple")
STAGES = (
    "block_input", "ple_output", "attention_input", "attention_inject",
    "gdn_decay", "gdn_beta", "gdn_qkv", "gdn_z", "gdn_convolution",
    "gdn_recurrent", "gdn_gated", "attention_output", "attention_residual",
    "ffn_input", "ffn_inject", "router_logits", "expert_weights", "shared_logit",
    "shared_weight", "routed", "shared", "moe_output", "block_output",
)
OPTIONAL_STAGES = {"ple_output", *(stage for stage in STAGES if stage.startswith("gdn_"))}


def run_trace(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mission-06"))
    from run_sglang import guard, run_guarded

    binary = args.binary.resolve(strict=True)
    pack = args.pack.resolve(strict=True)
    manifest = args.manifest.resolve()
    if manifest.exists():
        raise ValueError(f"manifest already exists: {manifest}")
    if not 0 <= args.first_position < len(args.ids) or args.timeout <= 0:
        raise ValueError("trace position must be within the history and timeout must be positive")

    name = "m13-ablation-" + uuid4().hex[:12]
    command = [
        "podman", "run", "--rm", "--name", name, "--network=none", "--pull=never",
        "--read-only", "--cap-drop=ALL", "--device", "nvidia.com/gpu=all",
        "-v", f"{binary.parent}:/binary:ro,z", "-v", f"{pack.parent}:/models:ro,z",
        "--entrypoint", f"/binary/{binary.name}", guard.IMAGE,
        "trace-m13", f"/models/{pack.name}", args.mode, str(args.first_position), *map(str, args.ids),
    ]
    return run_guarded(command, name, manifest, timeout_seconds=args.timeout)


def difference(left, right):
    import numpy as np

    left = np.atleast_1d(np.asarray(left, dtype=np.float32)).astype(np.float64)
    right = np.atleast_1d(np.asarray(right, dtype=np.float32)).astype(np.float64)
    if left.shape != right.shape or left.ndim != 1 or not left.size:
        raise ValueError("different or invalid tensor shapes in paired traces")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("non-finite operand in paired traces")
    delta = right - left
    changed = np.flatnonzero(delta)
    l2_squared = float(np.sum(delta ** 2))
    reference_squared = float(np.sum(left ** 2))
    return {
        "size": int(left.size),
        "changed": int(changed.size),
        "first_index": int(changed[0]) if changed.size else None,
        "max_abs": float(np.max(np.abs(delta))),
        "relative_l2": (l2_squared / reference_squared) ** 0.5 if reference_squared
        else None if changed.size else 0.0,
    }


def margin(record):
    scores = record["router_logits"]
    ids = record["expert_ids"]
    selected = set(ids)
    if not ids or len(selected) != len(ids) or not all(0 <= expert < len(scores) for expert in ids):
        raise ValueError("invalid selected experts in trace")
    weakest = min(ids, key=lambda i: (scores[i], -i))
    rejected = max((i for i in range(len(scores)) if i not in selected),
                   key=lambda i: (scores[i], -i), default=None)
    return {
        "last_selected": weakest,
        "first_rejected": rejected,
        "margin": scores[weakest] - scores[rejected] if rejected is not None else None,
    }


def routing(left, right):
    left_ids = left["expert_ids"]
    right_ids = right["expert_ids"]
    removed = sorted(set(left_ids) - set(right_ids))
    added = sorted(set(right_ids) - set(left_ids))
    return {
        "reference_ids": left_ids,
        "candidate_ids": right_ids,
        "reference_boundary": margin(left),
        "candidate_boundary": margin(right),
        "order_changed": left_ids != right_ids,
        "membership_changed": bool(added or removed),
        "removed": removed,
        "added": added,
        "changed_expert_scores": [
            {"expert": i, "reference": left["router_logits"][i], "candidate": right["router_logits"][i]}
            for i in sorted(added + removed)
        ],
    }


def read_record(stream, kind, position=None, layer=None):
    line = stream.readline()
    if not line:
        raise ValueError(f"{stream.name} ended before {kind} {position=} {layer=}")
    record = json.loads(line)
    if (record.get("type"), record.get("position"), record.get("layer")) != (kind, position, layer):
        raise ValueError(f"unexpected trace record in {stream.name}, expected {kind} {position=} {layer=}")
    return record


def compare(reference, candidate, per_layer=False):
    with reference.open() as lhs, candidate.open() as rhs:
        left_meta, right_meta = (read_record(stream, "trace") for stream in (lhs, rhs))
        fields = ("version", "layers", "first_position", "token_ids")
        if left_meta["version"] != 1 or any(left_meta[key] != right_meta[key] for key in fields):
            raise ValueError("trace versions, layer counts, positions and forced IDs must match")
        first = left_meta["first_position"]
        ids = left_meta["token_ids"]
        depth = left_meta["layers"]
        if not 0 <= first < len(ids) or depth <= 0:
            raise ValueError("invalid trace range or layer count")
        result = {
            "reference": left_meta["mode"], "candidate": right_meta["mode"],
            "token_ids": ids, "first_position": first, "layers": depth,
            "layers_observed": 0, "routing_order_changes": 0, "routing_membership_changes": 0,
            "head_top1_changes": 0,
            "first_tensor_difference": None, "first_routing_order_change": None,
            "first_routing_membership_change": None, "max_block_output_relative_l2": None,
            "positions": [],
        }
        for position in range(first, len(ids)):
            current = {"position": position, "first_tensor_difference": None}
            if per_layer:
                current["layer_differences"] = []
            for layer in range(depth):
                left, right = (read_record(stream, "layer", position, layer) for stream in (lhs, rhs))
                stages = {}
                for stage in STAGES:
                    if stage in OPTIONAL_STAGES and stage not in left and stage not in right:
                        continue
                    if stage not in left or stage not in right:
                        raise ValueError(f"{stage} missing from one trace at {position=} {layer=}")
                    metrics = difference(left[stage], right[stage])
                    stages[stage] = metrics
                    if metrics["changed"]:
                        evidence = {"position": position, "layer": layer, "stage": stage, **metrics}
                        for summary in (result, current):
                            if summary["first_tensor_difference"] is None:
                                summary["first_tensor_difference"] = evidence
                route = routing(left, right)
                result["layers_observed"] += 1
                for kind in ("order", "membership"):
                    if route[f"{kind}_changed"]:
                        result[f"routing_{kind}_changes"] += 1
                        key = f"first_routing_{kind}_change"
                        if result[key] is None:
                            result[key] = {"position": position, "layer": layer, **route}
                peak_key = "max_block_output_relative_l2"
                block = stages["block_output"]
                if block["relative_l2"] is not None and (
                    result[peak_key] is None or block["relative_l2"] > result[peak_key]["relative_l2"]
                ):
                    result[peak_key] = {"position": position, "layer": layer, **block}
                if per_layer:
                    current["layer_differences"].append({"layer": layer, "stages": stages, "routing": route})

            left, right = (read_record(stream, "head", position) for stream in (lhs, rhs))
            head = difference(left["logits"], right["logits"])
            for name, row in (("reference", left), ("candidate", right)):
                best, runner_up = row["top1"], row["top2"]
                head[f"{name}_top1"] = best
                head[f"{name}_top2"] = runner_up
                head[f"{name}_margin"] = row["logits"][best] - row["logits"][runner_up] if runner_up is not None else None
            result["head_top1_changes"] += left["top1"] != right["top1"]
            current["head"] = head
            if head["changed"]:
                evidence = {"position": position, "layer": None, "stage": "head_logits", **head}
                for summary in (result, current):
                    if summary["first_tensor_difference"] is None:
                        summary["first_tensor_difference"] = evidence
            result["positions"].append(current)
        if lhs.readline() or rhs.readline():
            raise ValueError("unexpected records after end of forced history")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run one trace under the shared GPU guard")
    run.add_argument("binary", type=Path)
    run.add_argument("pack", type=Path)
    run.add_argument("manifest", type=Path)
    run.add_argument("mode", choices=MODES)
    run.add_argument("first_position", type=int)
    run.add_argument("ids", type=int, nargs="+")
    run.add_argument("--timeout", type=int, default=240)
    check = commands.add_parser("compare", help="compare one pair of traces")
    check.add_argument("reference", type=Path)
    check.add_argument("candidate", type=Path)
    check.add_argument("--per-layer", action="store_true", help="include metrics for all captured layers")
    args = parser.parse_args()
    if args.command == "run":
        return run_trace(args)
    print(json.dumps(compare(args.reference, args.candidate, args.per_layer), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
