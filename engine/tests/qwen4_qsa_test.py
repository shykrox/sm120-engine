import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


PROBE = Path(sys.argv.pop(1)).resolve()


def write_fixture(path):
    payload = bytearray()
    objects = []
    bindings = {}
    base = "text/layers/0/attention/"

    def store(name, shape, fmt, layout, data):
        payload.extend(bytes(-len(payload) % 256))
        objects.append(dict(id=name, kind="tensor", shape=shape, format=fmt,
                            layout=layout, offset=len(payload), bytes=len(data)))
        payload.extend(data)
        bindings[name] = {"object": name}

    def q8(name, matrix, parts=()):
        width = len(matrix[0])
        raw = b"".join(bytes(x % 256 for x in row).ljust(128, b"\0") for row in matrix)
        scales = struct.pack("<4e", 1, 0, 0, 0) * len(matrix)
        store(name, [len(matrix), width], "q8_g32_fp16", "row_split_k128_v1",
              raw + bytes(-len(raw) % 256) + scales)
        if parts:
            del bindings[name]
        for binding, first, last in parts:
            bindings[base + binding] = {"parts": [{"object": name,
                                                  "range": [first * width, last * width]}]}

    basis = [[int(row == column) for column in range(4)] for row in range(4)]
    z = [0, 0, 0, 0]
    q8("text/token_embedding", basis)
    query = [[1, 1, 1, 1], z, z, z, z, [1, 1, 1, 1], z, z]
    key = query
    gate = [z, z, z, z, [1, 1, 1, 1], z, z, z]
    value = [[2, 6, 10, 14], z, z, z, [4, 8, 12, 16], z, z, z]
    q8("qkgv", query + key + gate + value,
       [("query", 0, 8), ("key", 8, 16), ("gate", 16, 24), ("value", 24, 32)])
    index = [z, z, [1, -1, -1, 0], z]
    q8("index", index * 2 + index, [("indexer_query", 0, 8), ("indexer_key", 8, 12)])
    q8(base + "output", [[1, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 1, 0, 0, 0], [0] * 8, [0] * 8])
    for norm in ("query_norm", "key_norm", "indexer_query_norm", "indexer_key_norm"):
        store(base + norm, [4], "bf16", "contiguous_le_v1", bytes(8))

    config = dict(model_type="qwen4_exp_text", hidden_size=4, vocab_size=4, num_hidden_layers=1,
                  layer_types=["full_attention"], max_position_embeddings=32, output_gate_type="sigmoid",
                  num_attention_heads=2, num_key_value_heads=2, head_dim=4, rms_norm_eps=1e-6,
                  indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=4, indexer_budget=4,
                  indexer_compress_ratio=4, rope_parameters=dict(rope_theta=10000000,
                                                                 partial_rotary_factor=0.5,
                                                                 mrope_section=[1, 0, 0]))
    files = [{"path": None, "payload_bytes": len(payload)}]
    directory = json.dumps(dict(components={"text": {"config": config}}, objects=objects,
                                bindings=bindings, files=files, uses=[])).encode()
    frame = struct.pack("<8sQ16s", b"NINFER\0\3", len(directory), bytes(range(16))) + directory
    path.write_bytes(frame + bytes(-len(frame) % 4096) + payload)


class Qwen4QsaTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="qwen4-qsa-fixture-")
        self.addCleanup(temp.cleanup)
        self.fixture = Path(temp.name) / "fixture.ninfer"
        write_fixture(self.fixture)

    def run_probe(self, *tokens, layer=0):
        return subprocess.run([PROBE, self.fixture, str(layer), *map(str, tokens)],
                              capture_output=True, text=True, check=False)

    def trace(self, *tokens):
        result = self.run_probe(*tokens)
        self.assertEqual(result.returncode, 0, result.stderr)
        return [json.loads(line) for line in result.stdout.splitlines()]

    def test_grouped_values_gate_and_partial_rope(self):
        first, second = self.trace(0, 0)
        self.assertEqual(first["output"], [1, 2.921875, 0, 0])
        self.assertEqual(first["query"][:4], [2, 0, 0, 0])
        self.assertEqual(second["value"], first["value"])
        self.assertEqual(second["query"][:4], [1.078125, 1.6796875, 0, 0])
        self.assertEqual(second["selected"], [0, 1])

    def test_selection_is_causal_at_the_budget_boundary(self):
        trace = self.trace(*([0] * 4 + [1] * 4 + [2, 3, 3, 3, 0]))
        self.assertEqual([row["position"] for row in trace], list(range(13)))
        self.assertEqual(trace[6]["selected"], list(range(7)))
        self.assertEqual(trace[7]["selected"], [4, 5, 6, 7])
        self.assertEqual(trace[8]["selected"], [4, 5, 6, 7, 8])
        self.assertEqual(trace[9]["selected"], [0, 1, 2, 3, 8, 9])
        self.assertEqual(trace[10]["selected"], [0, 1, 2, 3, 8, 9, 10])
        self.assertEqual(trace[11]["selected"], [0, 1, 2, 3])
        self.assertEqual(trace[9]["block_scores"], [0, 0])
        self.assertGreater(trace[8]["block_scores"][1], trace[8]["block_scores"][0])
        self.assertLess(trace[7]["pooled_key"][2], 0)
        self.assertEqual(trace[8]["pooled_key"], [])

    def test_non_qsa_layer_is_rejected(self):
        result = self.run_probe(0, layer=1)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("QSA layer", result.stderr)

    def test_forward_and_trace_have_identical_causal_state(self):
        tokens = [0] * 4 + [1] * 4 + [2, 3, 0]
        expected = self.trace(*tokens)[-2:]
        result = subprocess.run([PROBE, "--tail", "2", self.fixture, "0", *map(str, tokens)],
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([json.loads(line) for line in result.stdout.splitlines()], expected)


if __name__ == "__main__":
    unittest.main()
