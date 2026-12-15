"""SpecFabricRoute: the in-process serving adapter must produce the
identical token stream the wire session would — same verdicts, same
emissions, same vocab gate."""

import unittest

from specfabric.adapters import (
    LocalReferenceDraft,
    LocalReferenceVerify,
    make_verdict,
)
from specfabric.protocol import ProtocolError
from specfabric.route import SpecFabricRoute
from specfabric.sampling import emitted_tokens, verify_greedy
import random


class TestSpecFabricRoute(unittest.TestCase):
    def test_generate_matches_wire_session_token_for_token(self):
        draft = LocalReferenceDraft(depth=4, seed=7)
        verify = LocalReferenceVerify(greedy=True)
        route = SpecFabricRoute(draft, verify, mode="greedy", depth=4, seed=99)
        prompt = [3, 1, 4, 1, 5]
        result = route.generate(prompt, max_tokens=24)

        # replay the same session the socket path would run
        rng = random.Random(99).random
        context = list(prompt)
        expected: list[int] = []
        step_id = 0
        while len(expected) < 24:
            step = draft.propose(context, 4, step_id)
            verdict = make_verdict(step, verify, "greedy", rng, context)
            emitted = emitted_tokens(step.tokens, verdict)
            context.extend(emitted)
            expected.extend(emitted)
            step_id += 1
        self.assertEqual(result.tokens, expected[: len(result.tokens)])
        self.assertGreaterEqual(len(result.tokens), 24)
        self.assertGreater(result.proposed, 0)
        self.assertGreater(result.acceptance, 0.0)

    def test_max_tokens_is_a_hard_cap(self):
        # every step of a fully-accepting draft emits depth+1 tokens; the
        # result must stop AT the cap, not overshoot it.
        draft = LocalReferenceDraft(depth=4, seed=7)
        verify = LocalReferenceVerify(greedy=True)
        route = SpecFabricRoute(draft, verify, mode="greedy", depth=4, seed=99)
        result = route.generate([3, 1, 4, 1, 5], max_tokens=7)
        self.assertEqual(len(result.tokens), 7)
        # and the capped stream is still the exact committed prefix
        full = route.generate([3, 1, 4, 1, 5], max_tokens=7 + 1)
        self.assertEqual(result.tokens, full.tokens[:7])

    def test_vocab_mismatch_refuses_at_construction(self):
        draft = LocalReferenceDraft(vocab_size=64)
        verify = LocalReferenceVerify(vocab_size=128)
        with self.assertRaises(ValueError):
            SpecFabricRoute(draft, verify)

    def test_on_step_can_stop_the_session_early(self):
        draft = LocalReferenceDraft(depth=4)
        verify = LocalReferenceVerify(greedy=True)
        route = SpecFabricRoute(draft, verify)
        seen = []

        def stop_after_two(rs):
            seen.append(rs.step_id)
            return rs.step_id < 1

        result = route.generate([1, 2, 3], max_tokens=64, on_step=stop_after_two)
        self.assertEqual(seen, [0, 1])

    def test_greedy_emission_is_verify_argmax_stream(self):
        # losslessness: emitted tokens equal the verify engine's own
        # greedy continuation whatever the draft proposed
        verify = LocalReferenceVerify(greedy=True)
        draft = LocalReferenceDraft(depth=4)
        route = SpecFabricRoute(draft, verify, depth=4)
        prompt = [9, 8, 7]
        result = route.generate(prompt, max_tokens=12)
        # standalone greedy: feed the emitted prefix back through the
        # oracle's verify with a single-token draft each round
        context = list(prompt)
        for i in range(12):
            argmax, _ = verify.verify(context, [])
            nxt = argmax[0]
            self.assertEqual(result.tokens[i], nxt)
            context.append(nxt)


if __name__ == "__main__":
    unittest.main()
