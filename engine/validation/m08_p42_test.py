import math
import unittest

from m08_p42 import teacher_forced


class TeacherForcedTest(unittest.TestCase):
    def test_consumes_the_observed_next_id(self):
        trace = {"input_ids": [0, 1, 0], "prefill_tokens": 1,
                 "prefill_logits": [1000, 1000], "decode_logits": [[1001, 1000], [1000, 1000]]}
        result = teacher_forced(trace, trace, "a" * 64, "a" * 64)
        nll = (math.log(2) + math.log1p(math.exp(-1))) / 2
        self.assertAlmostEqual(result["reference_perplexity"], math.exp(nll))
        self.assertEqual(result["target_ids"], [1, 0])
        self.assertEqual(result["nll_change"], 0)

    def test_refuses_different_conditioning(self):
        trace = {"input_ids": [0, 1], "prefill_tokens": 1,
                 "prefill_logits": [0, 0], "decode_logits": [[0, 0]]}
        with self.assertRaises(ValueError):
            teacher_forced(trace, trace | {"input_ids": [1, 0]}, "a" * 64, "a" * 64)
        with self.assertRaises(ValueError):
            teacher_forced(trace, trace, "a" * 64, "b" * 64)
