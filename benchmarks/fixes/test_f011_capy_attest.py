import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from benchmarks.fixes.f011_capy_attest import attest, read_forced_ids


def completion(request_id, prompt_tokens, completion_tokens, cached_tokens=0):
    return {
        "id": request_id,
        "choices": [{"finish_reason": "length"}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def write_npy(path, shape=248320):
    header = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({shape},), }}"
    header += " " * (-(11 + len(header)) % 16) + "\n"
    path.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header.encode()
                     + b"\x00" * (248320 * 4))


class CapyAttestationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="f011-attest-test-")
        self.addCleanup(temp.cleanup)
        self.dump = Path(temp.name)
        self.ids = self.dump / "expected.txt"
        self.ids.write_bytes(b"42 43\n99 44 45\n")
        self.history = [42, 43, 99, 44, 45]
        self.prompt = "Témoin"
        self.witness = completion("witness-id", 2, 3)
        self.probe = completion("probe-id", 1, 1)
        self.summary = {
            "old_request": "finished", "new_request": "finished",
            "old_prompt_tokens": 2, "old_context_tokens": 5,
            "new_prompt_tokens": 1, "reused_tokens": 0, "recomputed_tokens": 1,
            "common_prefix_tokens": 0,
        }
        self.logit_shape = 248320
        self.changed_after_witness = False
        self.missing_logit = False

    def complete(self, prompt, count):
        logits = self.dump / "logits"
        if prompt == self.prompt:
            self.assertEqual(count, 3)
            logits.mkdir(exist_ok=True)
            write_npy(logits / "p000002.npy", self.logit_shape)
            if not self.missing_logit:
                write_npy(logits / "p000003.npy")
            return self.witness
        self.assertEqual(count, 1)
        diagnosis = self.dump / "prefill-miss" / "20261206T201000Z-001"
        diagnosis.mkdir(parents=True)
        for name, value in (("old_context.tokens.json", self.history),
                            ("new_prompt.tokens.json", [81]),
                            ("summary.json", self.summary)):
            (diagnosis / name).write_text(json.dumps(value))
        if self.changed_after_witness:
            with (logits / "p000002.npy").open("ab") as output:
                output.write(b"\x00")
        return self.probe

    def test_records_the_actual_prompt_suffix_and_consumed_logit_positions(self):
        result = attest(self.ids, self.prompt, 2, self.dump, self.complete)
        self.assertEqual(result["prompt_ids"], [42, 43])
        self.assertEqual(result["generated_ids"], [99, 44, 45])
        self.assertEqual(result["logits"]["2"]["consumed_id"], 99)
        self.assertEqual(result["logits"]["2"]["forced_next_id"], 44)
        self.assertEqual(result["logits"]["3"]["consumed_id"], 44)
        self.assertEqual(result["logits"]["3"]["forced_next_id"], 45)
        self.assertNotIn("4", result["logits"])
        self.assertEqual(result["forced_ids_sha256"], hashlib.sha256(b"42 43\n99 44 45\n").hexdigest())
        self.assertEqual(result["witness_request_id"], "witness-id")

    def test_preserves_startup_warmup_logits_separately(self):
        logits = self.dump / "logits"
        logits.mkdir()
        write_npy(logits / "p000001.npy")
        result = attest(self.ids, self.prompt, 2, self.dump, self.complete)
        self.assertEqual(result["generated_ids"], [99, 44, 45])
        self.assertTrue((self.dump / "warmup-logits" / "p000001.npy").is_file())
        self.assertFalse((logits / "p000001.npy").exists())

    def test_rejects_a_prompt_token_with_the_same_count(self):
        self.history[1] = 100
        with self.assertRaisesRegex(ValueError, "index 1"):
            attest(self.ids, self.prompt, 2, self.dump, self.complete)

    def test_rejects_a_generated_token_with_the_same_count(self):
        self.history[2] = 100
        with self.assertRaisesRegex(ValueError, "index 2"):
            attest(self.ids, self.prompt, 2, self.dump, self.complete)

    def test_rejects_a_witness_with_reused_prompt_tokens(self):
        self.witness = completion("witness-id", 2, 3, cached_tokens=1)
        with self.assertRaisesRegex(ValueError, "cold"):
            attest(self.ids, self.prompt, 2, self.dump, self.complete)

    def test_rejects_empty_or_out_of_range_expected_ids(self):
        for raw in (b"", b"+1", b"-1", b"248320", b"1_02"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                read_forced_ids(raw)

    def test_rejects_a_malformed_logit_shape_even_if_the_payload_has_the_expected_size(self):
        self.logit_shape = 4
        with self.assertRaisesRegex(ValueError, "logit shape"):
            attest(self.ids, self.prompt, 2, self.dump, self.complete)

    def test_rejects_a_missing_decode_position(self):
        self.missing_logit = True
        with self.assertRaisesRegex(ValueError, "logit positions"):
            attest(self.ids, self.prompt, 2, self.dump, self.complete)

    def test_rejects_logits_altered_by_the_probe(self):
        self.changed_after_witness = True
        with self.assertRaisesRegex(ValueError, "probe changed"):
            attest(self.ids, self.prompt, 2, self.dump, self.complete)

    def test_rejects_mismatched_metadata(self):
        self.summary["old_prompt_tokens"] = 1
        with self.assertRaisesRegex(ValueError, "old_prompt_tokens"):
            attest(self.ids, self.prompt, 2, self.dump, self.complete)
