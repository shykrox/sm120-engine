#!/usr/bin/env python3
"""CPU coverage for the F011 view index and native probe."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compiler"))
import f011_ninfer_index as index

HEADER = struct.Struct("<8sQ16s")
ARTIFACT = bytes(range(16))
REVISION = "0" * 40


def fixture(folder, edit=lambda _directory: None, *, encoding="utf-8", plans=False):
    blobs = bytearray()
    objects = []
    bindings = {}

    def tensor(name, shape, format, layout, data, **extra):
        blobs.extend(bytes((-len(blobs)) % 256))
        objects.append({"id": name, "kind": "tensor", "shape": shape, "format": format,
                        "layout": layout, "offset": len(blobs), "bytes": len(data), **extra})
        blobs.extend(data)

    def sliced_binding(name, object_id, first, last):
        bindings[name] = {"parts": [{"object": object_id, "range": [first, last]}]}

    width = 512 if plans else 128
    for layer in range(2):
        root = f"text/layers/{layer}/moe"
        bank = f"layer{layer}-bank"
        codes = bytes((0x98, 0xF1)) * (6 * width * width // 4)
        scales = bytes(range(64)) * (6 * width * width // 16 // 64)
        divisors = struct.pack("<6f", 1, 2, 3, 4, 5, 6)
        tensor(bank, [6 * width, width], "nvfp4", "block_scale_k16_m128x4_v1",
               codes + scales + divisors, divisors=6)
        for expert in range(2):
            for id, term in enumerate(("gate", "up", "down"), expert * 3):
                sliced_binding(f"{root}/experts/{expert}/{term}", bank,
                               id * width * width, (id + 1) * width * width)
    tensor("embedding", [4, width], "q8_g32_fp16", "row_split_k128_v1", bytes(4 * (width + width // 16)))
    bindings["text/token_embedding"] = {"object": "embedding"}
    tensor("head", [4, width], "q6_g64_fp16", "row_split_k128_v1", bytes(3 * width + width // 8 if plans else 528))
    bindings["text/output_head"] = {"object": "head"}
    ple = bytes(range(256)) + bytes(range(127, -1, -1)) + bytes(128) + struct.pack("<3H", 0x3f80, 0x4000, 0x4040)
    tensor("ple", [3, 128], "fp8_e4m3fn_row_bf16", "row_scale_v1", ple)
    bindings["text/layers/1/ple/table"] = {"object": "ple"}
    tensor("scalar", [], "fp32", "contiguous_le_v1", struct.pack("<I", 0x80000000))
    bindings["text/scalar"] = {"object": "scalar"}
    cut0 = objects[0]["offset"] + 17
    cut1 = objects[-2]["offset"] + 133
    config = {"model_type": "qwen4_exp_text", "num_hidden_layers": 2, "num_experts": 2,
              "hidden_size": width, "moe_intermediate_size": width, "vocab_size": 4}
    if plans:
        config.update(layer_types=["linear_attention", "full_attention"], num_experts_per_tok=1,
                      linear_num_key_heads=2, linear_key_head_dim=32, linear_num_value_heads=4,
                      linear_value_head_dim=32, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=32, indexer_n_heads=2, indexer_head_dim=32, indexer_budget=8,
                      indexer_compress_ratio=4, max_position_embeddings=32, indexer_kv_heads=1,
                      output_gate_type="sigmoid")
        for layer, kind, shapes in (
                (0, "gdn", {"a_projection": 4, "b_projection": 4, "query": 64, "key": 64, "value": 128, "z": 128}),
                (1, "attention", {"query": 128, "key": 64, "value": 64, "gate": 128,
                                  "indexer_key": 32, "indexer_query": 64})):
            for term, rows in shapes.items():
                id = f"{kind}-{term}"
                tensor(id, [rows, width], "q8_g32_fp16", "row_split_k128_v1", bytes(rows * (width + width // 16)))
                bindings[f"text/layers/{layer}/{kind}/{term}"] = {"object": id}
    parts = ["fixture.ninfer", "fixture.ninfer.part-0001", "fixture.ninfer.part-0002"]
    file_list = [{"path": name, "payload_bytes": count} for name, count in zip(
        [None, *parts[1:]], [cut0, cut1 - cut0, len(blobs) - cut1])]
    directory = {"files": file_list, "objects": objects, "bindings": bindings, "uses": [],
                 "components": {"text": {"config": config}},
                 "metadata": {"name": "fixture"}}
    edit(directory)
    raw = json.dumps(directory).encode(encoding)
    first = HEADER.pack(b"NINFER\0\3", len(raw), ARTIFACT) + raw
    paths = [folder / p for p in parts]
    paths[0].write_bytes(first + bytes((-len(first)) % 4096) + blobs[:cut0])
    for ordinal, payload in enumerate((blobs[cut0:cut1], blobs[cut1:]), 1):
        header = HEADER.pack(b"NINPRT\0\3", ordinal, ARTIFACT)
        paths[ordinal].write_bytes(header + bytes(4096 - len(header)) + payload)
    return paths, ple


class ViewIndexTests(unittest.TestCase):
    probe = None

    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory(prefix="f011-index-test-"))
        self.folder = Path(self.temp)

    def test_execution_plans_are_opt_in_and_bound_the_resident_decode(self):
        paths, _ = fixture(self.folder, plans=True)
        base = list(index.records(paths[0], REVISION))
        extended = list(index.records(paths[0], REVISION, execution_plans=True))
        self.assertEqual(extended[:len(base)], base)
        plans = extended[len(base):]
        groups = [p for p in plans if p["kind"] == "q8-fused-decode"]
        self.assertEqual([(group["layer"], group["rank"], group["positions"]) for group in groups],
                         [(0, 0, [0, 32]), (1, 1, [0, 11]), (1, 1, [11, 32])])
        gdn, dense, sparse = groups
        self.assertEqual([item["binding"].split("/")[-1] for item in gdn["matrices"]],
                         ["a_projection", "b_projection", "query", "key", "value", "z"])
        self.assertEqual([item["first_block"] for item in gdn["matrices"]], [0, 1, 2, 10, 18, 34])
        self.assertEqual(gdn["launch"], {"blocks": 50, "threads_per_block": 256})
        self.assertEqual(gdn["device_buffer_bytes"]["outputs_fp32"], (4 + 4 + 64 + 64 + 128 + 128) * 4)
        self.assertEqual(len(dense["matrices"]), 5)
        self.assertEqual(len(sparse["matrices"]), 6)
        moe = [p for p in plans if p["kind"] == "moe-routed-decode"]
        self.assertEqual([p["rank"] for p in moe], [0, 1])
        self.assertEqual(moe[0]["max_selected_experts"], 1)
        self.assertEqual(moe[0]["max_projections_per_token"], 3)
        self.assertEqual(moe[0]["device_buffer_bytes"]["matrix_offsets"], 2 * 3 * 24)
        self.assertEqual(moe[0]["device_buffer_bytes"]["projection_scratch_fp32"], 1024 * 4)
        manifest = self.folder / "fixture.planned.jsonl"
        manifest.write_bytes(b"".join(index.lines(paths[0], REVISION, execution_plans=True)))
        index.verify(paths[0], manifest, REVISION, execution_plans=True)
        with self.assertRaisesRegex(ValueError, "trailing index record"):
            index.verify(paths[0], manifest, REVISION)

    def test_execution_plan_keeps_only_geometry_proven_variants(self):
        def omit_optional_qsa_view(directory):
            del directory["bindings"]["text/layers/1/attention/indexer_query"]

        paths, _ = fixture(self.folder, omit_optional_qsa_view, plans=True)
        plans = [row for row in index.records(paths[0], REVISION, execution_plans=True)
                 if row["type"] == "execution-plan" and row.get("layer") == 1]
        self.assertEqual([(plan["positions"], plan["status"]) for plan in plans],
                         [([0, 11], "geometry-validated"), ([11, 32], "unavailable")])

        def alias_qsa_views(directory):
            bindings = directory["bindings"]
            bindings["text/layers/1/attention/value"] = bindings["text/layers/1/attention/key"]
            directory["components"]["text"]["config"]["num_experts_per_tok"] = 33

        paths, _ = fixture(self.folder, alias_qsa_views, plans=True)
        execution = [row for row in index.records(paths[0], REVISION, execution_plans=True)
                     if row["type"] == "execution-plan"]
        plans = [row for row in execution if row.get("layer") == 1]
        self.assertEqual([plan["status"] for plan in plans], ["unavailable", "unavailable"])
        self.assertTrue(all("overlapping source views" in plan["reason"] for plan in plans))
        self.assertEqual([row["status"] for row in execution if row["kind"] == "moe-routed-decode"], ["unavailable"])

    def test_exact_multipart_views_and_profiles(self):
        paths, ple = fixture(self.folder)
        rows = list(index.records(paths[0], REVISION))
        parts = [row for row in rows if row["type"] == "part"]
        self.assertEqual([p["sha256"] for p in parts], [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths])
        self.assertEqual([p["ordinal"] for p in parts], [0, 1, 2])
        bindings = {r["name"]: r["views"][0] for r in rows if r["type"] == "binding"}
        p = bindings["text/layers/1/ple/table"]["planes"]
        self.assertEqual([span[2] for span in p["codes"][3]], [133, 251])
        self.assertEqual(p["scales"][3][0], [2, 4096 + 512 - 133, 6])
        codes = b"".join(paths[part].read_bytes()[offset:offset + count] for part, offset, count in p["codes"][3])
        self.assertEqual(codes, ple[:384])
        gate = bindings["text/layers/0/moe/experts/0/gate"]
        self.assertEqual(gate["divisors"], [0, 1])
        self.assertEqual(gate["planes"]["codes"][3], [[0, parts[0]["payload_offset"], 17], [1, 4096, 8175]])
        self.assertEqual(bindings["text/layers/0/moe/experts/1/down"]["divisors"], [5, 6])
        prof = {r["name"]: r for r in rows if r["type"] == "profile"}
        self.assertEqual([rank["layers"] for rank in prof["f009-layer-parity"]["ranks"]], [[0], [1]])
        self.assertEqual([rank["expert_range"] for rank in prof["ep2-contiguous"]["ranks"]], [[0, 1], [1, 2]])
        self.assertEqual([rank["routed_bytes"] for rank in prof["f009-layer-parity"]["ranks"]], [55320, 55320])
        self.assertEqual([rank["routed_bytes"] for rank in prof["ep2-contiguous"]["ranks"]], [55320, 55320])

    def test_index_enforces_content_and_canonical_records(self):
        paths, _ = fixture(self.folder)
        manifest = self.folder / "fixture.index"
        manifest.write_bytes(b"".join(index.lines(paths[0], REVISION)))
        index.verify(paths[0], manifest, REVISION)
        original = manifest.read_bytes()
        for mutated in (original.replace(b'"ordinal":1', b'"ordinal":8', 1), original + b"{}\n", original[:-1]):
            manifest.write_bytes(mutated)
            with self.assertRaisesRegex(ValueError, "index record"):
                index.verify(paths[0], manifest, REVISION)
        manifest.write_bytes(original)
        with paths[2].open("r+b") as f:
            f.seek(4096)
            f.write(b"\0")
        with self.assertRaisesRegex(ValueError, "index record"):
            index.verify(paths[0], manifest, REVISION)

    def test_rejects_bad_part_ordinal_and_identity(self):
        paths, _ = fixture(self.folder)
        for offset in (8, 16):
            original = paths[1].read_bytes()
            with paths[1].open("r+b") as part:
                part.seek(offset)
                part.write(b"\xff")
            with self.assertRaisesRegex(ValueError, "continuation header"):
                list(index.records(paths[0], REVISION))
            paths[1].write_bytes(original)

    def test_rejects_non_utf8_directory_encodings(self):
        for encoding in ("utf-16", "utf-16-le", "utf-32", "utf-32-be"):
            with self.subTest(encoding=encoding):
                paths, _ = fixture(self.folder, encoding=encoding)
                with self.assertRaisesRegex(ValueError, "UTF-8"):
                    list(index.records(paths[0], REVISION))

    def test_rejects_escaped_surrogates_in_nested_values_and_keys(self):
        for value in (["\ud800"], {"\udfff": "value"}):
            with self.subTest(value=value):
                paths, _ = fixture(self.folder, lambda d: d["metadata"].update(extra=value))
                with self.assertRaisesRegex(ValueError, "unpaired surrogate"):
                    list(index.records(paths[0], REVISION))

    def test_preserves_unicode_scalar_from_a_valid_surrogate_pair(self):
        artifact_name = "Feyd89 \U0001f426"
        paths, _ = fixture(self.folder, lambda d: d["metadata"].update(name=artifact_name))
        header = list(index.records(paths[0], REVISION))[0]
        self.assertEqual(header["source"]["name"], artifact_name)

    def test_rejects_non_utf8_entry_file_name(self):
        paths, _ = fixture(self.folder)
        entry = paths[0].rename(self.folder / "fixture-\udcff.ninfer")
        with self.assertRaisesRegex(ValueError, "unpaired surrogate"):
            list(index.records(entry, REVISION))

    def test_rejects_bad_ranges_geometry_and_aliased_banks(self):
        def invalid_slice(d):
            d["bindings"]["text/layers/0/moe/experts/0/gate"]["parts"][0]["range"] = [1, 16385]

        def aliased_bank(d):
            d["bindings"]["text/layers/0/moe/experts/0/gate"] = d["bindings"]["text/layers/0/moe/experts/0/up"]

        for mutation, error in (
                (lambda d: d["objects"][0].update(bytes=2**64), "u64"),
                (lambda d: d["objects"][0].update(shape=[2**63, 128]), "overflow"),
                (lambda d: d["objects"][0].update(divisors=7), "NVFP4"),
                (lambda d: d["objects"][1].update(offset=0), "overlap"),
                (lambda d: d["objects"][1].update(id="layer0-bank"), "duplicate object"),
                (lambda d: d["objects"][0].update(offset=1), "alignment"),
                (lambda d: d["files"][1].update(path="../outside"), "continuation path"),
                (invalid_slice, "row boundary"), (aliased_bank, "overlap")):
            with self.subTest(error=error):
                paths, _ = fixture(self.folder, mutation)
                with self.assertRaisesRegex(ValueError, error):
                    list(index.records(paths[0], REVISION))

    def test_native_probe_matches_reference_across_part_boundary(self):
        if self.probe is None:
            self.skipTest("pass --probe to exercise the C++ consumer")
        paths, ple = fixture(self.folder)
        manifest = self.folder / "fixture.index"
        manifest.write_bytes(b"".join(index.lines(paths[0], REVISION)))
        args = [self.probe, str(paths[0]), str(manifest), "text/layers/1/ple/table", "codes", "116", "34"]
        self.assertEqual(subprocess.check_output(args), ple[116:150])
        original = manifest.read_bytes()
        manifest.write_bytes(original.replace(b'"elements":[0,384]', b'"elements":[0,383]', 1))
        result = subprocess.run(args, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, b"")

    def test_native_runtime_profile_rejects_malformed_placement(self):
        if self.probe is None:
            self.skipTest("pass --probe to exercise the C++ consumer")
        paths, _ = fixture(self.folder)
        manifest = self.folder / "fixture.index"
        records = list(index.records(paths[0], REVISION))
        write = lambda values: manifest.write_text("".join(json.dumps(x, separators=(",", ":")) + "\n" for x in values))
        write(records)
        args = [self.probe, str(paths[0]), str(manifest), "--profile", "2"]
        self.assertEqual(subprocess.check_output(args).decode().strip(), "0,1")
        profile = next(r for r in records if r.get("name") == "f009-layer-parity")
        import copy
        for mutation in (
                lambda p: p["ranks"][0].update(layers=[1]),
                lambda p: p["ranks"][0].update(layers=[]),
                lambda p: p["ranks"][1].update(rank=0),
                lambda p: p["ranks"][1].update(q6_head_rows=[0, 4]),
                lambda p: p.update(status="experimental")):
            mutated = copy.deepcopy(records)
            profile = next(r for r in mutated if r.get("name") == "f009-layer-parity")
            mutation(profile)
            write(mutated)
            self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)
        write(records + [copy.deepcopy(next(r for r in records if r.get("name") == "f009-layer-parity"))])
        self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)

    def test_native_projection_preserves_codes_scales_and_divisor_bits(self):
        if self.probe is None:
            self.skipTest("pass --probe to exercise the C++ consumer")
        paths, _ = fixture(self.folder)
        manifest = self.folder / "fixture.index"
        manifest.write_bytes(b"".join(index.lines(paths[0], REVISION)))
        args = [self.probe, str(paths[0]), str(manifest), "text/layers/0/moe/experts/1/down", "projection"]
        output = subprocess.check_output(args)
        self.assertEqual(output[:8192], bytes((0x98, 0xF1)) * 4096)
        self.assertEqual(output[8192:-4], bytes(range(64)) * 16)
        self.assertEqual(output[-4:], struct.pack("<f", 6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe")
    args, unittest_args = parser.parse_known_args()
    ViewIndexTests.probe = args.probe
    unittest.main(argv=[sys.argv[0], *unittest_args])
