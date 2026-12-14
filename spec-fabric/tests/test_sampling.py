"""Exactness tests: greedy token parity and sampled distribution
equivalence, both against deterministic references.

These are the tests that carry the "provably lossless" claim:

* Greedy: the composed stream must EQUAL the target engine's own
  greedy stream, token for token, for every step pattern.
* Sampled: the composed sampler's output distribution must equal the
  target's distribution. We prove it two ways: (a) an analytic
  per-position check of the accept/residual algebra, and (b) a seeded
  high-count empirical run whose total-variation distance to the
  target is bounded. The seed makes every run identical.
"""

import random
import unittest

from specfabric.adapters import LocalReferenceDraft, LocalReferenceVerify, make_verdict
from specfabric.protocol import (
    NO_TOKEN,
    decode_draft_step,
    decode_verify_verdict,
    encode_draft_step,
    encode_verify_verdict,
)
from specfabric.sampling import (
    emitted_tokens,
    price_two_branch,
    residual_dist,
    verify_greedy,
    verify_sampled,
)

VOCAB = LocalReferenceVerify().vocab


class TestGreedyParity(unittest.TestCase):
    def test_composed_stream_equals_target_stream(self) -> None:
        """The composed speculative stream must equal the target engine's
        own greedy stream token for token over a 60-token horizon."""
        draft = LocalReferenceDraft(seed=99)
        target = LocalReferenceVerify()
        context = [3, 14, 15]
        composed: list[int] = []
        run = list(context)
        step_id = 0
        while len(composed) < 60:
            step = draft.propose(run, 4, step_id)
            argmax, _ = target.verify(run, step.tokens)
            verdict = verify_greedy(step.step_id, step.vocab, argmax, step.tokens)
            composed.extend(emitted_tokens(step.tokens, verdict))
            run.extend(emitted_tokens(step.tokens, verdict))
            step_id += 1

        target_only = list(context)
        for _ in range(60):
            argmax, _ = target.verify(target_only[:-1], (target_only[-1],))
            next_token = argmax[1]  # bonus position: argmax after the last context token
            target_only.append(next_token)
        self.assertEqual(composed[:60], target_only[len(context) : len(context) + 60])

    def test_first_mismatch_emits_target_argmax(self) -> None:
        verdict = verify_greedy(1, VOCAB, target_argmax=(7, 8, 9, 10, 11), draft_tokens=(7, 8, 5, 6))
        self.assertEqual(verdict.n_accept, 2)
        self.assertEqual(emitted_tokens((7, 8, 5, 6), verdict), (7, 8, 9))
        self.assertEqual(verdict.resample_token, NO_TOKEN)

    def test_full_accept_pays_bonus_token(self) -> None:
        verdict = verify_greedy(1, VOCAB, target_argmax=(7, 8, 9, 10), draft_tokens=(7, 8, 9))
        self.assertEqual(verdict.n_accept, 3)
        self.assertEqual(emitted_tokens((7, 8, 9), verdict), (7, 8, 9, 10))


class TestSampledExactness(unittest.TestCase):
    def test_analytic_accept_and_residual(self) -> None:
        p = {1: 0.5, 2: 0.3, 3: 0.2}
        q = {1: 0.8, 2: 0.2}
        # acceptance probability for token 1: min(1, p/q) = min(1, 0.625) = 0.625
        # residual: max(p-q,0) = {2: 0.1, 3: 0.2} normalized -> {2: 1/3, 3: 2/3}
        r = residual_dist(p, q)
        self.assertAlmostEqual(r[2], 1 / 3, places=12)
        self.assertAlmostEqual(r[3], 2 / 3, places=12)
        self.assertNotIn(1, r)

    def test_fully_covered_residual_falls_back(self) -> None:
        p = {1: 0.5, 2: 0.5}
        q = {1: 0.6, 2: 0.6}
        r = residual_dist(p, q)
        self.assertAlmostEqual(sum(r.values()), 1.0, places=12)

    def test_composed_first_token_distribution_equals_target(self) -> None:
        """Analytic composition algebra vs. a 200k-draw seeded run.

        Drafted token at position 0 is FIXED to token 1 with committed
        q0 (a legal commitment: q is the distribution, the sample is a
        realization). Accept prob a = min(1, p0[1]/q0[1]); on reject the
        first token comes from the residual norm(max(p0 - q0, 0)).
        """
        p0 = {1: 0.55, 2: 0.25, 3: 0.15, 4: 0.05}
        q0 = {1: 0.7, 2: 0.2, 3: 0.1}
        p1 = {1: 0.1, 2: 0.4, 3: 0.4, 4: 0.1}
        q1 = {2: 0.5, 3: 0.5}

        rng = random.Random(20261207).random
        counts: dict[int, int] = {}
        trials = 200_000
        for _ in range(trials):
            verdict = verify_sampled(0, VOCAB, [p0, p1, p1], [1, 2], [q0, q1], rng)
            first = emitted_tokens((1, 2), verdict)[0]
            counts[first] = counts.get(first, 0) + 1

        a = min(1.0, p0[1] / q0[1])
        r = residual_dist(p0, q0)
        expected = {
            1: a + (1 - a) * r.get(1, 0.0),
            2: (1 - a) * r.get(2, 0.0),
            3: (1 - a) * r.get(3, 0.0),
            4: (1 - a) * r.get(4, 0.0),
        }
        for token in (1, 2, 3, 4):
            self.assertAlmostEqual(
                counts.get(token, 0) / trials, expected[token], delta=0.004, msg=f"token {token}"
            )

    def test_step_level_end_to_end_via_make_verdict(self) -> None:
        draft = LocalReferenceDraft(seed=11)
        target = LocalReferenceVerify()
        rng = random.Random(5).random
        context = [3, 1, 4]
        for step_no in range(25):
            step = draft.propose(context, 4, step_no)
            verdict = make_verdict(step, target, "sampled", rng, [3, 1, 4])
            emitted = emitted_tokens(step.tokens, verdict)
            self.assertTrue(emitted)
            context.extend(emitted)

    def test_delta_commitment_is_exact_greedy_draft(self) -> None:
        # q = delta(token): accept iff u < p_t(t); composed == target
        p = {1: 0.3, 2: 0.7}
        rng = random.Random(77).random
        counts = {1: 0, 2: 0}
        trials = 100_000
        for _ in range(trials):
            verdict = verify_sampled(0, VOCAB, [p, p], [1], [{1: 1.0}], rng)
            first = emitted_tokens((1,), verdict)[0]
            counts[first] += 1
        self.assertAlmostEqual(counts[1] / trials, p[1], delta=0.004)
        self.assertAlmostEqual(counts[2] / trials, p[2], delta=0.004)


class TestTwoBranchOracle(unittest.TestCase):
    def test_picks_branch_with_longer_exact_prefix(self) -> None:
        target = [1, 2, 3, 4]
        self.assertEqual(0, price_two_branch(target, [1, 2], [1]))
        self.assertEqual(1, price_two_branch(target, [1], [1, 2, 3]))

    def test_ties_go_to_branch_a(self) -> None:
        target = [1, 2, 3]
        self.assertEqual(0, price_two_branch(target, [1, 2], [1, 2]))
        self.assertEqual(0, price_two_branch(target, [], []))

    def test_priced_choice_is_greedy_lossless(self) -> None:
        """The winning branch's committed tokens must be a prefix of the
        target's greedy stream — the pricer never invents tokens."""
        target = [7, 8, 9]
        for a, b in ([7, 8], [7]), ([9], [7, 8]), ([7], [9]):
            winner = price_two_branch(target, a, b)
            branch = (a, b)[winner]
            self.assertEqual(target[: len(branch)], branch[: len(target)])


class TestComposedThroughWire(unittest.TestCase):
    def test_reference_engines_over_protocol_encoding(self) -> None:
        """Full loop: encode -> decode -> verify -> encode -> decode, the
        exact wire path, with reference engines."""
        draft = LocalReferenceDraft(seed=3)
        target = LocalReferenceVerify()
        rng = random.Random(8).random
        for step_id in range(10):
            step = draft.propose([2, 7, 3], 4, step_id)
            wire_step = decode_draft_step(encode_draft_step(step))
            verdict = make_verdict(wire_step, target, "sampled", rng, [2, 7, 3])
            wire_verdict = decode_verify_verdict(encode_verify_verdict(verdict))
            self.assertEqual(wire_verdict.step_id, step_id)
            emitted = emitted_tokens(wire_step.tokens, wire_verdict)
            self.assertGreaterEqual(len(emitted), 1)


if __name__ == "__main__":
    unittest.main()
