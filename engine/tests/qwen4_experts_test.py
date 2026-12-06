import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

from qwen4_experts_oracle import align, compare, run_probe, silu_product


PROBE = Path(sys.argv.pop(1)).resolve()
HIDDEN = 256
INTERMEDIATE = 128
SHARED = 65
EXPERTS = 3


def write_fixture(path, *, bad_divisor=False):
    payload = bytearray()
    objects = []
    bindings = {}
    root = "text/layers/0/moe/"

    def store(id_, raw, rows, columns, format_, layout, **geometry):
        payload.extend(bytes(-len(payload) % 256))
        offset = len(payload)
        payload.extend(raw)
        objects.append(dict(id=id_, kind="tensor", shape=[rows, columns], format=format_,
                            layout=layout, offset=offset, bytes=len(raw), **geometry))
        return offset

    def bind(name, id_, begin, rows, columns):
        bindings[root + name] = {"parts": [{"object": id_, "range": [begin * columns, (begin + rows) * columns]}]}

    def nvfp4(rows, columns, count, tag, invalid=()):
        raw = bytes((index * 17 + (index // 128) * 13 + tag) % 256 for index in range(rows * columns // 2))
        magnitudes = bytes([0, 7, 0x20, 0x23, 0x27, 0x2a, 0x2c, 0x2e])
        scales = bytes(magnitudes[(index * 7 + index // 16 + index // 512) % 8]
                       for index in range(rows * columns // 16))
        divisors = [0 if index in invalid else (index + tag) / 2 + 2 for index in range(count)]
        return raw + scales + struct.pack(f"<{count}f", *divisors)

    def q8(rows, columns, *, empty=False):
        width = align(columns, 128)
        stride = width // 32
        raw = bytearray(align(rows * width, 256))
        scales = [0.0] * (rows * stride)
        if not empty:
            for row in range(rows):
                for col in range(columns):
                    raw[row * width + col] = ((row * 17 + col * 37) % 127 - 63) % 256
                for group in range((columns + 31) // 32):
                    scales[row * stride + group] = (1 + (row * 17 + group * 7) % 5) / 512
        return raw + struct.pack(f"<{len(scales)}e", *scales)

    store("embedding", q8(1, HIDDEN, empty=True), 1, HIDDEN, "q8_g32_fp16", "row_split_k128_v1")
    bindings["text/token_embedding"] = {"object": "embedding"}

    # e37 places expert 2 first and ties 0 with 1. The shared score is a separate last row.
    router = [0] * ((EXPERTS + 1) * HIDDEN)
    for row, word in enumerate((0x3e80, 0x3e80, 0x3f00, 0xbe80)):
        router[row * HIDDEN + 37] = word
    store("router", struct.pack(f"<{len(router)}H", *router), EXPERTS + 1, HIDDEN, "bf16", "contiguous_le_v1")
    bind("router", "router", 0, EXPERTS, HIDDEN)
    bind("shared_score", "router", EXPERTS, 1, HIDDEN)

    gate_up_rows = EXPERTS * 2 * INTERMEDIATE
    down_rows = EXPERTS * HIDDEN
    # An unselected expert has an invalid divisor in the split fixture.
    bad_gate_divisors = (0, 2) if bad_divisor else (2,)
    gate_up = nvfp4(gate_up_rows, HIDDEN, EXPERTS * 2, 1, bad_gate_divisors)
    down = nvfp4(down_rows, INTERMEDIATE, EXPERTS, 2)
    split = store("gate_up", gate_up, gate_up_rows, HIDDEN, "nvfp4",
                  "block_scale_k16_m128x4_v1", divisors=EXPERTS * 2) + 17
    store("down", down, down_rows, INTERMEDIATE, "nvfp4", "block_scale_k16_m128x4_v1", divisors=EXPERTS)
    for expert in range(EXPERTS):
        prefix = f"experts/{expert}"
        bind(f"{prefix}/gate", "gate_up", 2 * expert * INTERMEDIATE, INTERMEDIATE, HIDDEN)
        bind(f"{prefix}/up", "gate_up", (2 * expert + 1) * INTERMEDIATE, INTERMEDIATE, HIDDEN)
        bind(f"{prefix}/down", "down", expert * HIDDEN, HIDDEN, INTERMEDIATE)

    store("shared_gate_up", q8(2 * SHARED, HIDDEN), 2 * SHARED, HIDDEN, "q8_g32_fp16", "row_split_k128_v1")
    store("shared_down", q8(HIDDEN, SHARED), HIDDEN, SHARED, "q8_g32_fp16", "row_split_k128_v1")
    bind("shared/gate", "shared_gate_up", 0, SHARED, HIDDEN)
    bind("shared/up", "shared_gate_up", SHARED, SHARED, HIDDEN)
    bindings[root + "shared/down"] = {"object": "shared_down"}

    part = path.with_suffix(".part")
    files = [{"path": None, "payload_bytes": split},
             {"path": part.name, "payload_bytes": len(payload) - split}]
    config = dict(model_type="qwen4_exp_text", hidden_size=HIDDEN, vocab_size=1, num_hidden_layers=1,
                  num_experts=EXPERTS, num_experts_per_tok=2, moe_intermediate_size=INTERMEDIATE,
                  shared_expert_intermediate_size=SHARED)
    metadata = json.dumps(dict(objects=objects, files=files, bindings=bindings,
                               components={"text": {"config": config}}, uses=[])).encode()
    artifact_id = bytes(range(16))
    entry_frame = struct.pack("<8sQ16s", b"NINFER\0\3", len(metadata), artifact_id) + metadata
    part_frame = struct.pack("<8sQ16s", b"NINPRT\0\3", 1, artifact_id).ljust(4096, b"\0")
    path.write_bytes(entry_frame.ljust(align(len(entry_frame), 4096), b"\0") + payload[:split])
    part.write_bytes(part_frame + payload[split:])


class Qwen4ExpertsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="qwen4-experts-test-")
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)
        self.fixture = self.temp / "experts.ninfer"
        self.basis = [float(index == 37) for index in range(HIDDEN)]

    def test_selected_experts_cross_a_part_with_unselected_divisor_untouched(self):
        write_fixture(self.fixture)
        result = compare(PROBE, self.fixture, 0, self.basis, self.temp)
        self.assertEqual(result["expert_ids"], [2, 0])
        self.assertEqual(result["routed_nvfp4_bytes_read"], 2 * (3 * HIDDEN * INTERMEDIATE * 9 // 16 + 12))

    def test_selected_divisor_must_be_positive(self):
        write_fixture(self.fixture, bad_divisor=True)
        result = run_probe(PROBE, self.fixture, 0, self.basis, self.temp)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid Qwen4 MoE NVFP4 divisor", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_layer_outside_config_is_rejected(self):
        write_fixture(self.fixture)
        result = run_probe(PROBE, self.fixture, 1, self.basis, self.temp)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unsupported Qwen4 MoE layer", result.stderr)

    def test_silu_oracle_rounds_the_fp32_intermediate_at_the_feyd89_boundary(self):
        self.assertEqual(silu_product(0.0341796875, 0.408203125), 0.007110595703125)


if __name__ == "__main__":
    unittest.main()
