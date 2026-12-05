import unittest

from m06_gates import binomial_upper, implementation, quality


class GatesTest(unittest.TestCase):
    def test_exact_implementation_does_not_ignore_single_changed_value(self):
        ref = {"prefill_logits": [0., 1.], "decode_logits": [[1., 0.]]}
        self.assertTrue(implementation(ref, ref)["pass"])
        trial = ref | {"prefill_logits": [0., 1.00001]}
        self.assertFalse(implementation(ref, trial)["pass"])

    def test_nonfinite_implementation_is_rejected(self):
        ref = {"prefill_logits": [0., 1.], "decode_logits": []}
        with self.assertRaises(ValueError):
            implementation(ref, ref | {"prefill_logits": [0., float("nan")]})

    def test_fp32_json_serializations_compare_exactly(self):
        ref = {"prefill_logits": [15.4213562], "decode_logits": []}
        trial = ref | {"prefill_logits": [15.421356201171875]}
        self.assertTrue(implementation(ref, trial)["pass"])

    def test_alignment_metadata_cannot_silently_disagree(self):
        ref = {"prefill_logits": [0., 1.], "decode_logits": [], "input_ids": [111]}
        with self.assertRaises(ValueError):
            implementation(ref, ref | {"input_ids": [112]})

    def test_quality_does_not_require_identical_tokens(self):
        corpus = [{"id": "test-item", "prompt": "p", "expected": "12", "split": "test",
                   "category": "math", "generate": 1}]
        ref = {"id": "test-item", "input_ids": [0], "generated_ids": [1], "text": "12",
               "prefill_logits": [0., 1.], "decode_logits": []}
        alternative = ref | {"generated_ids": [0], "prefill_logits": [1., 0.]}
        result = quality(corpus, [ref], [alternative], "test")
        self.assertEqual(result["candidate_correct"], 1)
        self.assertEqual(result["cases"][0]["shared_greedy_prefix"], 0)
        self.assertFalse(result["descriptive_noninferiority"])
        self.assertEqual(result["qualification"], "smoke_only")

    def test_binomial_boundary(self):
        self.assertAlmostEqual(binomial_upper(0, 6), 1 - 0.025 ** (1 / 6))
        self.assertEqual(binomial_upper(6, 6), 1.0)


if __name__ == "__main__":
    unittest.main()
