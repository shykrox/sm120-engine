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


def write_block_fixture(entry, *, misaligned_query=False):
    payload = bytearray()
    objects = []
    bindings = {}

    def allocate(name, shape, fmt, layout, data):
        start = (len(payload) + 255) // 256 * 256
        payload.extend(bytes(start - len(payload)))
        payload.extend(data)
        objects.append({"id": name, "kind": "tensor", "shape": shape, "format": fmt,
                        "layout": layout, "offset": start, "bytes": len(data)})

    def dense(name, shape, values, fmt="bf16"):
        if fmt == "bf16":
            data = b"".join(struct.pack("<f", x)[2:] for x in values)
        else:
            data = struct.pack(f"<{len(values)}f", *values)
        allocate(name, shape, fmt, "contiguous_le_v1", data)
        bindings[name] = {"object": name}

    def q8(name, matrix, parts=()):
        columns = len(matrix[0])
        codes = b"".join(bytes(x % 256 for x in row).ljust(128, b"\0") for row in matrix)
        scales = struct.pack("<4e", 1, 0, 0, 0) * len(matrix)
        allocate(name, [len(matrix), columns], "q8_g32_fp16", "row_split_k128_v1",
                 codes.ljust((len(codes) + 255) // 256 * 256, b"\0") + scales)
        if not parts:
            bindings[name] = {"object": name}
        for binding, first, last in parts:
            bindings[binding] = {"parts": [{"object": name,
                                           "range": [first * columns, last * columns]}]}

    layer = "text/layers/0/"
    q8("text/token_embedding", [[2, 0], [0, 4]])
    for sublayer in ("attn_hc", "ffn_hc"):
        hc = layer + sublayer + "/"
        dense(hc + "norm", [8], [0] * 8)
        q8(hc + "down_inject", [[0] * 8 for _ in range(5)],
           [(hc + "down", 0, 1), (hc + "inject", 1, 5)])
        q8(hc + "up", [[0] for _ in range(8)])

    gdn = layer + "gdn/"
    q8(gdn + "qkvz", [[1, 1], [1, -1], [1, 1], [1, -1], [0, 0], [0, 0]],
       [(gdn + "query", 0, 1), (gdn + "key", 1, 2), (gdn + "value", 2, 4), (gdn + "z", 4, 6)])
    if misaligned_query:
        bindings[gdn + "query"]["parts"][0]["range"] = [1, 3]
    q8(gdn + "ab", [[0, 0] for _ in range(4)],
       [(gdn + "a_projection", 0, 2), (gdn + "b_projection", 2, 4)])
    dense(gdn + "a_log", [2], [0, 0], "fp32")
    dense(gdn + "dt_bias", [2], [0, 0], "fp32")
    dense(gdn + "convolution", [2, 4], [1] * 8)
    dense(gdn + "norm", [1], [1])
    q8(gdn + "output", [[1, 0], [0, 1]])
    config = {"model_type": "qwen4_exp_text", "vocab_size": 2, "hidden_size": 2,
              "layer_types": ["linear_attention"], "hc_count": 4, "hc_lowrank": 1,
              "rms_norm_eps": 1e-6, "output_gate_type": "sigmoid", "linear_num_key_heads": 1,
              "linear_num_value_heads": 2, "linear_key_head_dim": 1,
              "linear_value_head_dim": 1, "linear_conv_kernel_dim": 2}
    directory = json.dumps({"components": {"text": {"config": config}}, "objects": objects,
                            "bindings": bindings, "uses": [],
                            "files": [{"path": None, "payload_bytes": len(payload)}]}).encode()
    frame = struct.pack("<8sQ16s", b"NINFER\0\3", len(directory), ARTIFACT_ID)
    entry.write_bytes((frame + directory).ljust((len(frame) + len(directory) + 4095) // 4096 * 4096,
                                               b"\0") + payload)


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

    def test_block_probe_keeps_causal_convolution_and_gdn_state(self):
        write_block_fixture(self.entry)
        result = self.run_cli("block-probe", self.entry, "0", "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        self.assertEqual(output["token_ids"], [0, 1])
        first, second = output["tokens"]
        self.assertEqual(first["attention_input"], [0.70703125, 0])
        self.assertEqual(first["attention_inject"], [1, 1, 1, 1])
        self.assertEqual(first["gdn_qkv"], [0.70703125] * 4)
        self.assertEqual(second["gdn_convolution"][1], 0)
        self.assertGreater(second["gdn_recurrent"][0], 0)
        self.assertEqual(first["gdn_output"], [0.5, 0.5])
        self.assertEqual(first["attention_residual"], [2.5, 0.5] * 4)
        self.assertEqual(first["ffn_inject"], [1, 1, 1, 1])
        standalone = self.run_cli("block-probe", self.entry, "1")
        self.assertEqual(standalone.returncode, 0, standalone.stderr)
        self.assertNotEqual(second["gdn_output"], json.loads(standalone.stdout)["tokens"][0]["gdn_output"])

    def test_block_probe_rejects_nonrow_slice(self):
        write_block_fixture(self.entry, misaligned_query=True)
        result = self.run_cli("block-probe", self.entry, "0")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)
        self.assertIn("row range", result.stderr)

    def test_generation_requires_input_tokens_before_loading_weights(self):
        result = self.run_cli("generate", self.entry)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)
        self.assertIn("provide at least one Qwen4 input token ID", result.stderr)

    def test_tp2_qsa_requires_cuda_executable(self):
        result = self.run_cli("generate-f011-qsa-tp2", self.entry, "1", "0")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)
        self.assertIn("use sm120-qwen4-cuda for CUDA generation", result.stderr)


if __name__ == "__main__":
    unittest.main()
