"""Compare the last fixed prefill position across CPU and CapyFlash TP2."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("dump", type=Path)
    parser.add_argument("response", type=Path)
    args = parser.parse_args()
    cpu = json.loads(args.cpu.read_text())
    capy = json.loads(args.response.read_text())
    assert len(cpu["token_ids"]) == capy["result"]["usage"]["prompt_tokens"]
    position = len(cpu["token_ids"]) - 1
    assert len(cpu["last_position_layers"]) == cpu["layers_executed"]

    comparisons = []
    posfile = f"p{position:06d}.npy"
    for layer, actual in enumerate(cpu["last_position_layers"]):
        source = args.dump / "hidden" / f"L{layer:02d}" / posfile
        reference = np.load(source, allow_pickle=False).reshape(-1).astype(np.float64)
        actual = np.asarray(actual, dtype=np.float64)
        assert reference.shape == actual.shape and np.isfinite(reference).all() and np.isfinite(actual).all()
        difference = actual - reference
        comparisons.append({
            "layer": layer, "components": len(actual),
            "max_abs": float(np.max(np.abs(difference))),
            "relative_l2": float(np.linalg.norm(difference) / np.linalg.norm(reference)),
            "capy_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        })
    print(json.dumps({
        "capy_metadata": json.loads((args.dump / "meta.json").read_text()),
        "cpu_input_ids": cpu["token_ids"], "position": position,
        "capy_reported_input_count": capy["result"]["usage"]["prompt_tokens"],
        "logits_captured_at_position": (args.dump / "logits" / posfile).exists(),
        "layers": comparisons,
    }, indent=2))


if __name__ == "__main__":
    main()
