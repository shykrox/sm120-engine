import random
import unittest

from reference import decode, prompt_lookup


class Target:
    vocab_size = 8

    def __init__(self, prompt, predict, *, context_limit=64):
        self.tokens = list(prompt)
        self.predict = predict
        self.context_limit = context_limit
        self.verified = []
        self.rewinds = []
        self.next = [self.predict(self.tokens)]

    @property
    def position(self):
        return len(self.tokens)

    def next_token(self):
        return self.next[-1]

    def append(self, token):
        if self.position >= self.context_limit:
            raise ValueError("full")
        self.tokens.append(token)
        self.next.append(self.predict(self.tokens))

    def verify(self, candidates):
        self.verified.append(candidates)
        predictions = [self.next_token()]
        for token in candidates:
            self.append(token)
            predictions.append(self.next_token())
        return predictions

    def truncate(self, position):
        self.rewinds.append(position)
        removed = self.position - position
        if removed:
            del self.tokens[-removed:]
            del self.next[-removed:]


class GreedyReferenceTest(unittest.TestCase):
    def test_longest_ngram_then_recent_match_and_bounded_lookback(self):
        self.assertEqual(prompt_lookup([1, 2, 4, 1, 6, 1, 2], 2, 2, 20), (4, 1))
        self.assertEqual(prompt_lookup([1, 2, 1, 3, 1], 1, 2, 20), (3, 1))
        self.assertEqual(prompt_lookup([2, 3, 4, 5, 2], 4, 3, 3), ())
        self.assertEqual(prompt_lookup([2, 2], 4, 0, 3), ())

    def test_partial_accept_rewinds_and_appends_correction(self):
        prompt = [1, 2, 1]
        target = Target(prompt, lambda xs: {1: 2, 2: 3, 3: 4}.get(xs[-1], 5))
        result = decode(target, prompt, 3, max_draft=2)
        self.assertEqual(result.tokens, (2, 3, 4))
        self.assertEqual(target.verified, [(2, 1)])
        self.assertEqual(target.rewinds, [4])
        self.assertEqual(target.tokens, [1, 2, 1, 2, 3, 4])
        self.assertEqual((result.rounds[0].accepted, result.rounds[0].outcome), (1, "correction"))

    def test_full_accept_bonus_and_zero_budget_restriction(self):
        prompt = [1, 2, 3, 1]
        predict = lambda xs: {1: 2, 2: 3, 3: 4}.get(xs[-1], 5)
        t = Target(prompt, predict)
        result = decode(t, prompt, 3, max_draft=2)
        self.assertEqual(result.tokens, (2, 3, 4))
        self.assertEqual((result.rounds[0].accepted, result.rounds[0].outcome), (2, "bonus"))
        self.assertEqual(t.rewinds, [])
        t = Target(prompt, predict, context_limit=6)
        result = decode(t, prompt, 99, max_draft=2)
        self.assertEqual(result.tokens, (2, 3))
        self.assertEqual(result.rounds[0].outcome, "limit")
        self.assertEqual(decode(t, t.tokens, 0).tokens, ())

    def test_eos_proposal_verified_accepted_or_rejected(self):
        prompt = [1, 7, 4, 1]
        t = Target(prompt, lambda xs: 7)
        result = decode(t, prompt, 4, eos_ids={7})
        self.assertEqual(result.tokens, (7,))
        self.assertEqual(t.verified, [(7,)])
        self.assertEqual((result.rounds[0].accepted, result.rounds[0].outcome), (1, "eos"))
        t = Target(prompt, lambda xs: {1: 6, 6: 0}.get(xs[-1], 7))
        result = decode(t, prompt, 4, eos_ids={0, 7})
        self.assertEqual(result.tokens, (6, 0))
        self.assertEqual(t.rewinds, [len(prompt)])
        self.assertEqual(t.tokens, prompt + [6, 0])

    def test_eos_correction_bonus_and_greedy_paths(self):
        prompt = [1, 2, 1]
        cases = ((lambda xs: 7, 2, "correction", (7,)),
                 (lambda xs: 2 if xs[-1] == 1 else 7, 1, "bonus", (2, 7)),
                 (lambda xs: 7, 0, "greedy", (7,)))
        for predictor, width, outcome, expected in cases:
            with self.subTest(outcome=outcome):
                t = Target(prompt, predictor)
                r = decode(t, prompt, 4, eos_ids={7}, max_draft=width)
                self.assertEqual(r.tokens, expected)
                self.assertEqual(t.tokens, prompt + list(expected))
                self.assertEqual(r.rounds[0].outcome, outcome)

    def test_verify_failure_restores_tokens_and_next_prediction(self):
        class BadVerify(Target):
            def verify(self, candidates):
                super().verify(candidates)
                return (4,)

        class FailedAppend(Target):
            def append(self, token):
                super().append(token)
                if token == 4:
                    raise OSError("after writing cache")

        prompt = [1, 2, 1]
        for implementation, exception in ((BadVerify, ValueError), (FailedAppend, OSError)):
            with self.subTest(implementation=implementation):
                t = implementation(prompt, lambda xs: 4)
                with self.assertRaises(exception):
                    decode(t, prompt, 3, max_draft=2)
                self.assertEqual(t.tokens, prompt)
                self.assertEqual(t.next_token(), 4)
                self.assertEqual(t.rewinds[-1], len(prompt))

    def test_invalid_eos_or_draft_is_rejected_before_target_mutation(self):
        prompt = [1, 2, 1]
        t = Target(prompt, lambda xs: 0)
        with self.assertRaises(ValueError):
            decode(t, prompt, 3, eos_ids={8})
        with self.assertRaises(ValueError):
            decode(t, prompt, 3, proposer=lambda tokens, limit: (8,))
        self.assertEqual((t.verified, t.tokens), ([], prompt))

    def test_round_failure_preserves_earlier_commits(self):
        class FailOnSecondRound(Target):
            def append(self, token):
                super().append(token)
                if token == 5:
                    raise OSError("after write")

        prompt = [1, 2]
        t = FailOnSecondRound(prompt, lambda xs: 5 if xs[-1] == 4 else 4)
        with self.assertRaises(OSError):
            decode(t, prompt, 3, max_draft=0)
        self.assertEqual(t.tokens, [1, 2, 4])
        self.assertEqual(t.next_token(), 5)
        self.assertEqual(t.rewinds, [3])

    def test_randomized_parity_against_independent_greedy(self):
        rng = random.Random(120)
        for _ in range(500):
            table = [rng.randrange(8) for _ in range(64)]
            prompt = [rng.randrange(6) for _ in range(rng.randint(1, 25))]
            horizon = rng.randrange(25)
            width = rng.randrange(13)
            capacity = len(prompt) + rng.randrange(25)

            def predict(tokens):
                return table[(3 * tokens[-1] + sum(tokens[-4:]) + len(tokens)) % len(table)]

            expected = []
            for _ in range(min(horizon, capacity - len(prompt))):
                token = predict(prompt + expected)
                expected.append(token)
                if token == 7:
                    break
            t = Target(prompt, predict, context_limit=capacity)
            result = decode(t, prompt, horizon, eos_ids={7}, max_draft=width)
            self.assertEqual(result.tokens, tuple(expected))
            self.assertEqual(t.tokens, prompt + expected)
            self.assertTrue(all(len(x) <= width for x in t.verified))


if __name__ == "__main__":
    unittest.main()
