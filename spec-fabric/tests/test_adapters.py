import sys
import types
import unittest

from specfabric.adapters import LlamaCppPyVerifyGreedy


class _Row:
    def __init__(self, i):
        self.i = i

    def argmax(self):
        return self.i

    def __array__(self, dtype=None):
        import numpy as np

        row = np.zeros(8, dtype=dtype or np.float64)
        row[self.i % 8] = 1.0
        row[(self.i + 1) % 8] = 0.5
        return row


class _Scores:
    def __getitem__(self, i):
        return _Row(i)


class _Ctx:
    """Emulates a KV cache that refuses partial seq_rm (iSWA-style)."""

    def __init__(self):
        self.rm_calls = []
        self.cp_calls = []
        self.clears = 0

    def kv_cache_seq_rm(self, seq_id, p0, p1):
        self.rm_calls.append((seq_id, p0, p1))
        return p0 == 0  # only whole-sequence removal succeeds

    def kv_cache_seq_cp(self, src, dst, p0, p1):
        self.cp_calls.append((src, dst, p0, p1))

    def kv_cache_clear(self):
        self.clears += 1


class _Llama:
    def __init__(self, **kwargs):
        self._ctx = _Ctx()
        self.n_tokens = 0
        self.evals = []

    def eval(self, tokens):
        self.evals.append(list(tokens))
        self.n_tokens += len(tokens)

    @property
    def scores(self):
        return _Scores()


def _engine():
    fake = _Llama()
    prev = sys.modules.get("llama_cpp")
    sys.modules["llama_cpp"] = types.SimpleNamespace(
        Llama=lambda **kwargs: fake)
    try:
        engine = LlamaCppPyVerifyGreedy("/m.gguf", 100, 1)
    finally:
        if prev is None:
            del sys.modules["llama_cpp"]
        else:
            sys.modules["llama_cpp"] = prev
    return engine, fake


class LlamaCppPyVerifyRewindTest(unittest.TestCase):
    def test_scratch_rows_restored_via_checkpoint_not_partial_rm(self):
        engine, fake = _engine()
        ctx = [10, 11, 12, 13, 14]
        engine.verify(ctx, [20, 21])
        # committed prefix evaled once, then ctx tail + draft rows
        self.assertEqual(fake.evals, [[10, 11, 12, 13], [14, 20, 21]])
        # committed state checkpointed into seq 1
        self.assertIn((0, 1, 0, -1), fake._ctx.cp_calls)
        # next call: no partial-rm attempt; seq 0 dropped and re-copied
        engine.verify(ctx + [22], [30])
        self.assertNotIn((0, 10, -1), [c for c in fake._ctx.rm_calls])
        self.assertIn((0, 0, -1), fake._ctx.rm_calls)
        self.assertIn((1, 0, 0, -1), fake._ctx.cp_calls)
        # only the new committed token + scratch rows got eval'd
        self.assertEqual(fake.evals[2:], [[14], [22, 30]])

    def test_divergence_wipes_and_reevals_kept_prefix(self):
        engine, fake = _engine()
        engine.verify([10, 11, 12, 13, 14], [20])
        engine.verify([99, 98, 97, 96], [1, 2])  # diverges at index 0
        # kept prefix is empty -> nothing re-evaled, whole context+rows fresh
        self.assertEqual(fake.evals[-2:], [[99, 98, 97], [96, 1, 2]])
        self.assertIn((0, 0, -1), fake._ctx.rm_calls)

    def test_step_uses_batched_verify(self):
        engine, _ = _engine()
        out = engine.step([5, 6, 7])
        self.assertEqual(out, 2)  # argmax of scores row at index want=2


if __name__ == "__main__":
    unittest.main()


class LlamaCppVerifyBatchedTest(unittest.TestCase):
    """The HTTP verifier makes ONE /completion call per step: the engine's
    own greedy continuation yields the same argmax the k+1 serial scoring
    calls did, plus the per-position top-2 the margin check reads."""

    def test_one_completion_call_returns_argmax_and_top2(self):
        import io
        import json
        from unittest import mock

        from specfabric.adapters import LlamaCppVerifyGreedy

        calls = []

        import math

        def fake_urlopen(req, timeout=None):
            calls.append(json.loads(req.data))
            payload = {"completion_probabilities": [
                {"id": 11, "logprob": math.log(0.7),
                 "top_logprobs": [{"id": 11, "logprob": math.log(0.7)},
                                  {"id": 22, "logprob": math.log(0.2)}]},
                {"id": 22, "logprob": math.log(0.9),
                 "top_logprobs": [{"id": 22, "logprob": math.log(0.9)},
                                  {"id": 33, "logprob": math.log(0.05)}]},
                {"id": 33, "logprob": math.log(0.8),
                 "top_logprobs": [{"id": 33, "logprob": math.log(0.8)},
                                  {"id": 11, "logprob": math.log(0.1)}]},
            ]}
            return io.BytesIO(json.dumps(payload).encode())

        engine = LlamaCppVerifyGreedy("http://v:1", 100, 7)
        with mock.patch("urllib.request.urlopen", fake_urlopen):
            argmax, top2 = engine.verify([1, 2, 3], [11, 22])

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["prompt"], [1, 2, 3])
        self.assertEqual(calls[0]["n_predict"], 3)
        self.assertEqual(calls[0]["temperature"], 0.0)
        self.assertTrue(calls[0]["cache_prompt"])
        self.assertEqual(argmax, [11, 22, 33])
        self.assertAlmostEqual(top2[0][11], math.log(0.7))
        self.assertAlmostEqual(top2[0][22], math.log(0.2))
        self.assertEqual(len(top2), 3)

    def test_verify_pads_short_window_at_eos(self):
        """Target emits EOS inside the draft window: the argmax stream pads
        with EOS so the k+1 protocol contract holds (positions past a
        committed EOS are never consulted)."""
        import io
        import json
        import math
        from unittest import mock

        from specfabric.adapters import LlamaCppVerifyGreedy, ProtocolError

        def fake_urlopen(req, timeout):
            payload = {"stop": True, "stop_type": "eos",
                       "completion_probabilities": [
                           {"id": 11, "logprob": math.log(0.9),
                            "top_logprobs": [{"id": 11, "logprob": math.log(0.9)}]},
                           {"id": 99, "logprob": math.log(0.8),
                            "top_logprobs": [{"id": 99, "logprob": math.log(0.8)}]},
                       ]}
            return io.BytesIO(json.dumps(payload).encode())

        engine = LlamaCppVerifyGreedy("http://v:1", 100, 7, eos_token=99)
        with mock.patch("urllib.request.urlopen", fake_urlopen):
            argmax, top2 = engine.verify([1, 2, 3], [11, 22, 44, 55])
        self.assertEqual(argmax, [11, 99, 99, 99, 99])
        self.assertEqual(len(top2), 5)

        engine = LlamaCppVerifyGreedy("http://v:1", 100, 7)
        with mock.patch("urllib.request.urlopen", fake_urlopen):
            with self.assertRaises(ProtocolError):
                engine.verify([1, 2, 3], [11, 22, 44, 55])
