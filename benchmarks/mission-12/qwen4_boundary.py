#!/usr/bin/env python3
"""Measure controlled substitutions of captured Feyd89 block boundaries on CPU."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine" / "tests"))
from qwen4_experts_oracle import Pack, silu_product


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def bf16(values):
    words = np.asarray(values, dtype=np.float32).view(np.uint32)
    return ((words + 0x7fff + ((words >> 16) & 1)) & 0xffff0000).view(np.float32)


def fma(multiplier, values, addend):
    return np.asarray(np.float64(multiplier) * np.asarray(values, dtype=np.float64) + addend,
                      dtype=np.float32)


def distance(actual, expected):
    actual = np.asarray(actual, dtype=np.float32).astype(np.float64)
    expected = np.asarray(expected, dtype=np.float32).astype(np.float64)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("incompatible shapes or non-finite result")
    delta = actual - expected
    baseline = np.linalg.norm(expected)
    error = np.linalg.norm(delta)
    return {"reference_l2": float(baseline), "l2": float(error),
            "relative_l2": float(error / baseline) if baseline else None,
            "max_abs": float(np.max(np.abs(delta)))}


def compare_fields(actual, expected):
    fields = ("attention_input", "attention_gate", "attention_output", "attention_residual",
              "qsa_query", "qsa_key", "qsa_value", "qsa_attended",
              "gdn_qkv", "gdn_convolution", "gdn_recurrent", "ffn_input", "ffn_gate",
              "router_logits", "routed", "shared", "moe_output", "residual")
    return {field: distance(actual[field], expected[field]) for field in fields if expected[field]}


def router(row, other):
    scores = np.asarray(row["router_logits"], dtype=np.float32)
    ids = row["experts"]
    rejected = min((i for i in range(len(scores)) if i not in ids), key=lambda i: (-scores[i], i))
    boundary = ids[-1]
    result = {
        "experts": ids, "weights": row["expert_weights"], "shared_gate": row["shared_gate"],
        "best_rejected": rejected, "margin": float(scores[boundary]) - float(scores[rejected]),
        "best_rejected_logit": float(scores[rejected]), "last_selected_logit": float(scores[boundary]),
    }
    if other is not None:
        removed = sorted(set(other["experts"]) - set(ids))
        added = sorted(set(ids) - set(other["experts"]))
        result.update(removed=removed, added=added,
                      changed_expert_logits={i: float(scores[i]) for i in removed + added})
    return result


class VectorPack(Pack):
    """Use the existing Pack reader with NumPy reductions for selected FP4 experts."""

    @staticmethod
    def nvfp4_projection(raw, swizzled, divisor, inputs):
        columns = len(inputs)
        rows = len(raw) * 2 // columns
        groups = columns // 16
        natural = (np.frombuffer(swizzled, dtype=np.uint8)
                   .reshape(rows // 128, groups // 4, 32, 4, 4)
                   .transpose(0, 3, 2, 1, 4).reshape(rows, groups))
        if natural.max() > 126:
            raise ValueError("invalid NVFP4 scale")
        code = np.arange(127)
        scales = np.ldexp((1 + (code & 7) / 8), (code >> 3) - 7)
        scales[:8] = code[:8] / 512
        magnitude = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])
        code_value = np.concatenate((magnitude, -magnitude))
        packed = np.frombuffer(raw, dtype=np.uint8).reshape(rows, groups, 8)
        x = np.asarray(inputs, dtype=np.float64).reshape(groups, 8, 2)
        products = code_value[packed & 15] * x[..., 0] + code_value[packed >> 4] * x[..., 1]
        return bf16(np.sum(np.sum(products, axis=-1) * scales[natural], axis=1) / divisor)

    def expert(self, layer, index, input_row):
        root = f"text/layers/{layer}/moe/experts/{index}"
        gate = self.project(f"{root}/gate", input_row)
        up = self.project(f"{root}/up", input_row)
        product = [silu_product(g, u) for g, u in zip(gate, up, strict=True)]
        return self.project(f"{root}/down", product)


def merge_experts(row, experts, ids, weights):
    output = np.zeros_like(next(iter(experts.values())))
    for index, weight in zip(ids, weights, strict=True):
        output = fma(weight, experts[index], output)
    return output, bf16(fma(row["shared_gate"], row["shared"], output))


def inject(row, output):
    gate = np.asarray(row["ffn_gate"], dtype=np.float32)[:, None]
    residual = np.asarray(row["attention_residual"], dtype=np.float32).reshape(len(gate), -1)
    return bf16(residual + gate * output).ravel()


def replacement(pack, layer, source, target, capy):
    selected, alternate = source["experts"], target["experts"]
    if set(selected) == set(alternate):
        return None
    ids = sorted(set(selected) | set(alternate))
    inputs = bf16(source["ffn_input"])
    experts = {index: pack.expert(layer, index, inputs) for index in ids}
    routed, output = merge_experts(source, experts, selected, source["expert_weights"])
    validation = {"routed": distance(routed, source["routed"]),
                  "moe": distance(output, source["moe_output"]),
                  "residual": distance(inject(source, output), source["residual"])}
    if any(metric["relative_l2"] > 0.0002 for metric in validation.values()):
        raise RuntimeError(f"expert oracle differs from native arithmetic: {validation}")

    scores = np.asarray(source["router_logits"], dtype=np.float32)
    counterfactual = sorted(alternate, key=lambda index: (-scores[index], index))
    selected_scores = scores[counterfactual]
    exp = np.array([math.exp(float(delta)) for delta in selected_scores - selected_scores[0]],
                   dtype=np.float32)
    weights = exp / np.cumsum(exp)[-1]
    cf_routed, cf_moe = merge_experts(source, experts, counterfactual, weights)
    cf_output = inject(source, cf_moe)
    removed = sorted(set(selected) - set(alternate))
    added = sorted(set(alternate) - set(selected))
    delta_continuous = np.zeros_like(cf_routed, dtype=np.float64)
    for index in set(selected) & set(alternate):
        delta = float(weights[counterfactual.index(index)]) - source["expert_weights"][selected.index(index)]
        delta_continuous += delta * experts[index].astype(np.float64)

    def weighted_sum(route_ids, route_weights, members):
        result = np.zeros_like(cf_routed, dtype=np.float64)
        for index in members:
            result += float(route_weights[route_ids.index(index)]) * experts[index].astype(np.float64)
        return result

    outgoing = weighted_sum(selected, source["expert_weights"], removed)
    incoming = weighted_sum(counterfactual, weights, added)
    original = np.asarray(source["residual"], dtype=np.float32).astype(np.float64)
    actual_delta = np.asarray(target["residual"], dtype=np.float32) - original
    cf_delta = cf_output.astype(np.float64) - original
    return {
        "oracle_validation": validation, "removed": removed, "added": added,
        "forced_experts": counterfactual, "forced_weights": weights.tolist(),
        "removed_routed_l2": float(np.linalg.norm(outgoing)),
        "added_routed_l2": float(np.linalg.norm(incoming)),
        "replacement_routed_l2": float(np.linalg.norm(incoming - outgoing)),
        "renormalization_routed_l2": float(np.linalg.norm(delta_continuous)),
        "forced_vs_source_routed": distance(cf_routed, source["routed"]),
        "forced_vs_source_moe": distance(cf_moe, source["moe_output"]),
        "forced_vs_source_residual": distance(cf_output, source["residual"]),
        "forced_vs_target_residual": distance(cf_output, target["residual"]),
        "forced_vs_capy": distance(cf_output, capy),
        "projection_on_actual_delta": float(np.dot(cf_delta, actual_delta) / np.dot(actual_delta, actual_delta)),
    }


def m11_capture(folder, layer, positions):
    files = [folder / "hidden" / f"L{layer:02}" / f"p{i:06}.npy" for i in positions]
    inputs = [np.load(path, allow_pickle=False) for path in files]
    if any(row.dtype != np.dtype("<f4") or not np.isfinite(row).all() for row in inputs):
        raise ValueError(f"invalid capture dtype or values for layer {layer}")
    return tuple(row.reshape(-1) for row in inputs), [file_hash(path) for path in files]


def run_probe(probe, pack, arguments, inputs=None):
    raw = None if inputs is None else np.asarray(inputs, dtype="<f4").tobytes()
    run = subprocess.run([probe, pack, *arguments], input=raw, capture_output=True, check=True)
    return [json.loads(row) for row in run.stdout.splitlines()]


def replay_report(rows, native, expected, incoming, native_incoming):
    return [{
        "position": i,
        "input_vs_native": distance(incoming[i], native_incoming[i]),
        "output_vs_capy": distance(row["residual"], expected[i]),
        "output_vs_native": distance(row["residual"], native[i]["residual"]),
        "gdn_state_l2": row["state_l2"],
        "router": router(row, native[i]),
        **({"last_position_fields_vs_native": compare_fields(row, native[i])} if i == len(rows) - 1 else {}),
    } for i, row in enumerate(rows)]


def analyze(args):
    history = json.loads(args.native_trace.read_text())
    ids = history["token_ids"]
    layers = (2, 3, 4)
    if len(ids) < 2:
        raise ValueError("at least two tokens are needed to distinguish the prefix from the current input")
    native = run_probe(args.probe, args.pack, ["native", *map(str, ids)])
    captures = {layer: m11_capture(args.capy_dump, layer, range(len(ids))) for layer in layers}
    capy = {layer: captures[layer][0] for layer in layers}
    native_rows = {layer: tuple(row for row in native if row["layer"] == layer) for layer in layers}
    native_residual = {}
    for layer, rows in native_rows.items():
        if [row["position"] for row in rows] != list(range(len(ids))):
            raise ValueError(f"native probe dropped or duplicated positions in layer {layer}")
        native_residual[layer] = tuple(np.asarray(row["residual"], dtype="<f4") for row in rows)
        m11_last = np.asarray(history["last_position_layers"][layer], dtype="<f4")
        np.testing.assert_array_equal(native_residual[layer][-1], m11_last)
        previous = [row["experts"] for row in history["evidence"] if row["layer"] == layer]
        if [row["experts"] for row in rows] != previous:
            raise ValueError(f"native routing in layer {layer} differs from M11")

    layers_report = {}
    with ExitStack() as stack:
        pack = VectorPack(args.pack, stack)
        expected_width = pack.config["hc_count"] * pack.config["hidden_size"]
        if any(len(row) != expected_width for layer in layers for row in capy[layer]):
            raise ValueError("capture width differs from model configuration")
        previous_replay = {}
        hc_cases = ("hc_double_sum", "hc_small_batch_approx")
        for layer in (3, 4):
            baseline = native_residual[layer - 1]
            capy_input = capy[layer - 1]
            cases = {
                "native": baseline,
                "capy": capy_input,
                "capy_current_only": (*baseline[:-1], capy_input[-1]),
                "capy_prefix_only": (*capy_input[:-1], baseline[-1]),
            }
            cases.update(previous_replay)
            trials = {name: run_probe(args.probe, args.pack, ["replay", str(layer)], rows)
                      for name, rows in cases.items()}
            if layer == 3:
                mirror = run_probe(args.probe, args.pack, ["replay", str(layer), "native_hc"], capy_input)
                if mirror != trials["capy"]:
                    raise ValueError("the HC arithmetic probe does not reproduce the native block")
                for arithmetic in hc_cases:
                    case = f"capy_{arithmetic}"
                    cases[case] = capy_input
                    trials[case] = run_probe(args.probe, args.pack, ["replay", str(layer), arithmetic], capy_input)
                previous_replay = {
                    "capy_layer2_via_native_layer3": tuple(row["residual"] for row in trials["capy"]),
                    **{f"capy_layer2_via_layer3_{arithmetic}":
                       tuple(row["residual"] for row in trials[f"capy_{arithmetic}"])
                       for arithmetic in hc_cases},
                }
            native_trial = trials["native"]
            for name, rows in trials.items():
                if [row["position"] for row in rows] != list(range(len(ids))):
                    raise ValueError(f"replay {name} lost positions in layer {layer}")
            for own, original in zip(native_trial, native_rows[layer], strict=True):
                np.testing.assert_array_equal(np.asarray(own["residual"], dtype="<f4"),
                                              np.asarray(original["residual"], dtype="<f4"))
                if own["experts"] != original["experts"]:
                    raise ValueError("replay routing differs from native graph")
            layers_report[layer] = {
                "scenarios": {name: replay_report(rows, native_trial, capy[layer], cases[name], baseline)
                              for name, rows in trials.items()},
                **({"hc_arithmetic_vs_matched_native": {
                    arithmetic: compare_fields(trials[f"capy_{arithmetic}"][-1], trials["capy"][-1])
                    for arithmetic in hc_cases}, "hc_mirror_is_exact": True} if layer == 3 else {}),
                "expert_replacements": [{
                    "position": i,
                    "native_input_capy_selection": replacement(
                        pack, layer, native_row, matched_row, capy[layer][i]),
                    "capy_input_native_selection": replacement(
                        pack, layer, matched_row, native_row, capy[layer][i]),
                } for i, (native_row, matched_row) in enumerate(zip(native_trial, trials["capy"], strict=True))
                    if set(native_row["experts"]) != set(matched_row["experts"])],
            }

        return {
            "token_ids": ids,
            "host": {"os": platform.platform(), "libc": platform.libc_ver()},
            "metadata_sha256": pack.metadata_sha256,
            "probe_sha256": file_hash(args.probe),
            "m11_native_trace_sha256": file_hash(args.native_trace),
            "m11_capy_capture_sha256": {layer: item[1] for layer, item in captures.items()},
            "m11_capy_metadata": json.loads((args.capy_dump / "meta.json").read_text()),
            "layers": layers_report,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("capy_dump", type=Path)
    parser.add_argument("native_trace", type=Path)
    args = parser.parse_args()
    args.probe = args.probe.resolve()
    print(json.dumps(analyze(args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
