import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


BINARY = Path(sys.argv.pop(1)).resolve()
ARTIFACT_ID = bytes(range(16))


def write_fixture(entry, *, split=True, bad_part=False, bad_router_range=False, **descriptor_fields):
    # Three rows, K=35 padded to 128. The code plane occupies 384 bytes.
    # The scale plane starts on byte 512 and contains four FP16 values per row.
    matrix = bytearray(536)
    matrix[0:2] = bytes([4, 254])
    matrix[32] = 8
    matrix[128:130] = bytes([255, 7])
    matrix[160] = 1
    matrix[256:258] = bytes([3, 250])
    matrix[288] = 2
    struct.pack_into("<12e", matrix, 512, 0.5, 0.25, 0, 0, 2, 4, 0, 0, 1, 0.125, 0, 0)
    router_offset = 1024
    router = [0.0] * (3 * 35)
    router[1], router[36], router[71] = 0.125, -0.5, 64.0
    router_bytes = struct.pack("<105H", *(struct.unpack("<I", struct.pack("<f", x))[0] >> 16
                                        for x in router))
    payload = (bytes(256) + matrix).ljust(router_offset, b"\0") + router_bytes
    split_at = 280 if split else len(payload)
    part = entry.with_name(entry.name + ".part-0001")
    files = [{"path": None, "payload_bytes": split_at}]
    if split:
        files.append({"path": part.name, "payload_bytes": len(payload) - split_at})
        artifact_id = bytes(16) if bad_part else ARTIFACT_ID
        frame = struct.pack("<8sQ16s", b"NINPRT\0\3", 1, artifact_id).ljust(4096, b"\0")
        part.write_bytes(frame + payload[split_at:])

    descriptor = {
        "id": "embedding",
        "kind": "tensor",
        "shape": [3, 35],
        "format": "q8_g32_fp16",
        "layout": "row_split_k128_v1",
        "offset": 256,
        "bytes": len(matrix),
    }
    directory = json.dumps({
        "components": {"text": {"config": {
            "model_type": "qwen4_exp_text", "vocab_size": 3, "hidden_size": 35,
            "num_experts": 2,
        }}},
        "objects": [descriptor | descriptor_fields, {
            "id": "router_with_shared_score", "kind": "tensor", "shape": [3, 35],
            "format": "bf16", "layout": "contiguous_le_v1",
            "offset": router_offset, "bytes": len(router_bytes),
        }],
        "bindings": {
            "text/token_embedding": {"object": "embedding"},
            "text/layers/0/moe/router": {"parts": [{
                "object": "router_with_shared_score",
                "range": [0, 105 if bad_router_range else 70],
            }]},
        },
        "uses": [],
        "files": files,
    }).encode()
    frame = struct.pack("<8sQ16s", b"NINFER\0\3", len(directory), ARTIFACT_ID)
    entry.write_bytes((frame + directory).ljust(4096, b"\0") + payload[:split_at])


class Qwen4EmbeddingTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.entry = Path(directory.name) / "fixture.ninfer"

    def run_cli(self, *args):
        return subprocess.run([BINARY, *args], capture_output=True, text=True, check=False)

    def test_selects_two_planes_and_preserves_id_order(self):
        write_fixture(self.entry)
        result = self.run_cli("embed", self.entry, "2", "0", "2", "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        self.assertEqual(output["token_ids"], [2, 0, 2, 1])
        self.assertEqual(output["hidden_size"], 35)
        self.assertEqual(output["embeddings"], [
            [3, -6] + [0] * 30 + [0.25, 0, 0],
            [2, -1] + [0] * 30 + [2, 0, 0],
            [3, -6] + [0] * 30 + [0.25, 0, 0],
            [-2, 14] + [0] * 30 + [4, 0, 0],
        ])

    def test_rejects_token_outside_vocab_without_partial_output(self):
        write_fixture(self.entry, split=False)
        result = self.run_cli("embed", self.entry, "0", "3")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)
        self.assertIn("vocabulary", result.stderr)

    def test_rejects_wrong_embedding_format(self):
        write_fixture(self.entry, format="q6_g64_fp16")
        result = self.run_cli("embed", self.entry, "0")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("embedding format", result.stderr)

    def test_rejects_shape_inconsistent_with_config(self):
        write_fixture(self.entry, shape=[3, 36])
        result = self.run_cli("embed", self.entry, "0")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("embedding shape", result.stderr)

    def test_rejects_foreign_continuation(self):
        write_fixture(self.entry, bad_part=True)
        result = self.run_cli("embed", self.entry, "0")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("continuation header", result.stderr)

    def test_rejects_object_outside_payload(self):
        write_fixture(self.entry, offset=1024)
        result = self.run_cli("embed", self.entry, "0")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("embedding range", result.stderr)

    def test_router_projects_synthetic_basis_vector_excluding_shared_score(self):
        write_fixture(self.entry)
        result = self.run_cli("router-probe", self.entry, "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        self.assertEqual(output["input"], {"kind": "synthetic_basis_vector", "index": 1})
        self.assertEqual(output["logits"], [0.125, -0.5])

    def test_router_rejects_range_that_includes_shared_score(self):
        write_fixture(self.entry, bad_router_range=True)
        result = self.run_cli("router-probe", self.entry, "1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("router range", result.stderr)

    def test_generation_reports_missing_operations_before_loading_weights(self):
        result = self.run_cli("generate", self.entry)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)
        for operator in ("GDN", "QSA", "PLE", "MoE"):
            self.assertIn(operator, result.stderr)


if __name__ == "__main__":
    unittest.main()
