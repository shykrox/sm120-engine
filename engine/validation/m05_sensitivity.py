"""Summarize every Qwen3-8B projection from an all-layers numerical replay."""
import argparse
import json
from pathlib import Path
from statistics import median

from m04_nvfp4_report import LOCAL_MODES, paired, sha256


def summarize(metrics, logits):
    projections = {}
    families = {}
    for line in metrics.read_text().splitlines():
        trial = json.loads(line)
        name = trial["tensor"]
        if name in projections:
            raise ValueError(f"duplicate projection {name}")
        fields = {}
        for mode in LOCAL_MODES:
            relative = [token[mode]["relative_l2"] for token in trial["tokens"]]
            fields[mode] = [median(relative), max(relative)]
        projections[name] = fields
        family = name.split(".")[-2]
        families.setdefault(family, []).append(fields)
    if len(projections) != 253 or not all(len(families.get(family, [])) == 36 for family in (
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    )) or "lm_head.weight" not in projections:
        raise ValueError("expected all 36 Qwen3-8B layers and the head")
    paths = json.loads(logits.read_text())
    reference = paths.pop("reference")
    return {
        "raw_sha256": {"metrics": sha256(metrics), "logits": sha256(logits)},
        "projection_count": len(projections),
        "projection_values": ["median_relative_l2", "maximum_relative_l2"],
        "projections": projections,
        "family_medians": {
            name: {mode: median(row[mode][0] for row in rows) for mode in LOCAL_MODES}
            for name, rows in families.items()
        },
        "logits": {key: [paired(a, b) for a, b in zip(reference, values, strict=True)]
                   for key, values in paths.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("logits", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.metrics, args.logits), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
