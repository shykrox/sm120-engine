"""Exercise the v1 Four-over-Six writer with a hand-checked BF16 checkpoint."""

import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest


class FourOverSixPackTest(unittest.TestCase):
    def test_adaptive_factors_nibbles_and_padding(self):
        four = [6, -6, 5, -5, .75, -.75, .3125, -.3125, 1.5, -1.5, 2.25, -2.25, 3, -3, 4.5, -4.5]
        six = [6, -6, 4, -4, 3, -3, 2, -2, 1.5, -1.5, 1, -1, .5, -.5, 1.75, -1.75]
        zero = [0] * 16
        tie = [6, -6, 0, -0.0] + [0] * 12
        row = four + six + zero + tie
        matrix = row * 64
        names = [f"model.layers.0.{name}.weight" for name in (
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
            "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
        )] + ["lm_head.weight"]
        weights = b"".join(struct.pack("<f", value)[2:] for value in matrix)
        header = json.dumps({name: {"dtype": "BF16", "shape": [64, 64],
                                   "data_offsets": [i * len(weights), (i + 1) * len(weights)]}
                             for i, name in enumerate(names)}).encode()
        config = {"model_type": "qwen3", "hidden_size": 64, "intermediate_size": 64,
                  "num_hidden_layers": 1, "num_attention_heads": 1, "num_key_value_heads": 1,
                  "head_dim": 64, "vocab_size": 64, "max_position_embeddings": 64}
        with tempfile.TemporaryDirectory(prefix="m06-fos-fixture-") as temp:
            root = Path(temp)
            model = root / "model"
            model.mkdir()
            (model / "config.json").write_text(json.dumps(config))
            (model / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + weights * len(names))
            packer = os.environ.get("SM120_PACK", "engine/build/sm120-pack")
            out = root / "adaptive"
            result = subprocess.run([packer, model, out, "--fouroversix"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual({p.name for p in out.iterdir()}, {name + ".p4" for name in names})
            packed = (out / "lm_head.weight.p4").read_bytes()
            self.assertEqual(struct.unpack_from("<8sQQf", packed), (b"SM120P41", 64, 64, 1 / 256))
            expected_row = bytes.fromhex(
                "e6d59180a2b3c4d5 f7e6d5c4b3a291c4 0000000000000000 f780000000000000"
            )
            self.assertEqual(packed[28:28 + 2048], expected_row * 64)
            expected_scales = bytes([124, 120, 0, 120] * 2 + [0] * 8) * 32
            self.assertEqual(packed[28 + 2048:], expected_scales)
            baseline = root / "standard"
            result = subprocess.run([packer, model, baseline], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            standard = (baseline / "lm_head.weight.p4").read_bytes()
            self.assertEqual(struct.unpack_from("<8sQQf", standard), (b"SM120P41", 64, 64, 1 / 128))
            self.assertEqual(standard[28 + 2048:28 + 2048 + 4], bytes([112, 112, 0, 112]))


if __name__ == "__main__":
    unittest.main()
