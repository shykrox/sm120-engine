import copy
import unittest
import m05_quality as q


class QualityTest(unittest.TestCase):
    def setUp(self):
        self.item = {"id": "x", "prompt": "Question?", "expected": "yes", "generate": 2, "split": "test", "category": "fact"}
        self.trace = {"id": "x", "input_ids": [2, 1], "generated_ids": [1, 0], "prefill_logits": [0., 1.], "decode_logits": [[1., 0.]], "text": "yes"}

    def test_equal_trace_passes_and_wrong_answer_fails_task_gate(self):
        result = q.evaluate([self.item], [self.trace], [self.trace], "test")
        self.assertTrue(result["fidelity_pass"])
        self.assertTrue(result["task_noninferiority_pass"])
        candidate = copy.deepcopy(self.trace)
        candidate["text"] = "no"
        result = q.evaluate([self.item], [self.trace], [candidate], "test")
        self.assertTrue(result["fidelity_pass"])
        self.assertFalse(result["task_noninferiority_pass"])

    def test_divergence_compares_only_common_prefix_and_fails_gate(self):
        candidate = copy.deepcopy(self.trace)
        candidate.update(generated_ids=[0, 0], prefill_logits=[1., 0.], decode_logits=[[2., 0.]])
        result = q.evaluate([self.item], [self.trace], [candidate], "test")
        self.assertFalse(result["fidelity_pass"])
        self.assertEqual(len(result["cases"][0]["steps"]), 1)

    def test_mismatched_prompts_and_bad_trace_rejected(self):
        candidate = copy.deepcopy(self.trace)
        candidate["input_ids"] = [9]
        with self.assertRaises(ValueError):
            q.evaluate([self.item], [self.trace], [candidate], "test")
        candidate = copy.deepcopy(self.trace)
        candidate["generated_ids"] = [0, 0]
        with self.assertRaises(ValueError):
            q.evaluate([self.item], [self.trace], [candidate], "test")

    def test_missing_duplicate_and_nonfinite_data_rejected(self):
        with self.assertRaises(ValueError):
            q.evaluate([self.item], [self.trace], [], "test")
        with self.assertRaises(ValueError):
            q.evaluate([self.item], [self.trace, self.trace], [self.trace], "test")
        candidate = copy.deepcopy(self.trace)
        candidate["prefill_logits"][0] = float("nan")
        with self.assertRaises(ValueError):
            q.evaluate([self.item], [self.trace], [candidate], "test")

    def test_cross_split_duplicate_prompt_rejected(self):
        other = dict(self.item, id="y", split="calibration", prompt="  question?  ")
        with self.assertRaises(ValueError):
            q.validate_corpus([self.item, other])


if __name__ == "__main__":
    unittest.main()
