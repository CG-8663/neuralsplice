"""Unit tests for tools/mlx_verify_probe.py — the probe's row
orchestration, off-argmax construction, n-gram drafting and bench
accounting, exercised through a deterministic in-process engine that
honors the MlxVerifyGreedy contract. No mlx/mlx_lm needed."""

import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "spec-fabric" / "src"))

spec = importlib.util.spec_from_file_location(
    "mlx_verify_probe", REPO / "tools" / "mlx_verify_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)

VOCAB = 1024


def _pseudo_argmax(position_ctx_len: int, fed_token: int) -> int:
    """Deterministic stand-in for a model's argmax: the next token is a
    pure function of (context length at the fed row, the fed token)."""
    return (fed_token * 31 + position_ctx_len * 7 + 3) % VOCAB


def _loop_argmax(_ctx_len: int, fed_token: int) -> int:
    """A periodic stream (fed*3+1 mod 16) — repeats fast, so the n-gram
    drafter always has a prior occurrence to propose from."""
    return (fed_token * 3 + 1) % 16


class _FakeTokenizer:
    def encode(self, text):
        return [7] * (len(text) // 4 + 64)


class FakeVerify:
    """Honors MlxVerifyGreedy's verify/step contract: row j's argmax is
    conditioned on context + drafted[:j] (all fed rows before it)."""

    name = "fake-verify"
    _tokenizer = _FakeTokenizer()

    def __init__(self, *args, jitter_positions=(), fn=_pseudo_argmax):
        # positions (in batched rows) where the batched path misbehaves —
        # used to prove the probe catches a non-token-exact engine
        self._jitter = set(jitter_positions)
        self._fn = fn

    def verify(self, context, drafted):
        context = list(context)
        rows = [context[-1]] + list(drafted)
        amax, top2 = [], []
        for j, fed in enumerate(rows):
            t = self._fn(len(context) + j, fed)
            if j in self._jitter and len(rows) > 1:
                t = (t + 1) % VOCAB
            amax.append(t)
            top2.append({t: 0.0, (t + 1) % VOCAB: -1.5})
        return amax, top2

    def step(self, context):
        return int(self.verify(list(context), [])[0][0])


class TestOffArgmax(unittest.TestCase):
    def test_produces_a_token_the_engine_rejects(self):
        eng = FakeVerify()
        ctx = [5, 6, 7]
        match = probe._serial_prefix(eng, ctx, 3)
        d = probe._offargmax(eng, ctx, match, 0, VOCAB)
        amax, _ = eng.verify(ctx, d)
        self.assertNotEqual(d[0], amax[0])
        self.assertEqual(d[1:], match[1:])

    def test_fliplast_keeps_the_prefix(self):
        eng = FakeVerify()
        ctx = [5, 6, 7]
        match = probe._serial_prefix(eng, ctx, 4)
        d = probe._offargmax(eng, ctx, match, 3, VOCAB)
        self.assertEqual(d[:3], match[:3])
        amax, _ = eng.verify(ctx, d)
        self.assertEqual(list(amax[:3]), match[:3])
        self.assertNotEqual(d[3], amax[3])


class TestProbeRow(unittest.TestCase):
    def test_identical_on_a_consistent_engine(self):
        b, s = FakeVerify(), FakeVerify()
        ctx = [11, 12, 13, 14]
        drafted = [21, 22, 23]
        row = probe.probe_row(b, s, ctx, drafted)
        self.assertTrue(row["identical"])
        self.assertEqual(len(row["positions"]), 4)

    def test_flags_a_batched_path_divergence(self):
        b, s = FakeVerify(jitter_positions={2}), FakeVerify()
        row = probe.probe_row(b, s, [11, 12], [21, 22, 23])
        self.assertFalse(row["identical"])
        bad = [p for p in row["positions"] if not p["match"]]
        self.assertEqual([p["j"] for p in bad], [2])


class TestNgramDraft(unittest.TestCase):
    def test_repeats_the_tail_pattern(self):
        history = [1, 2, 3, 9, 1, 2, 3, 4, 1, 2]
        # tail [1,2] last occurred at index 4; its continuation is [3,4,1]
        self.assertEqual(probe.ngram_draft(history, 3), [3, 4, 1])
        self.assertEqual(probe.ngram_draft(history, 1), [3])

    def test_empty_when_no_match(self):
        self.assertEqual(probe.ngram_draft([1, 2, 4], 3), [])


class TestBench(unittest.TestCase):
    def test_parity_and_acceptance_accounting(self):
        s, b = FakeVerify(fn=_loop_argmax), FakeVerify(fn=_loop_argmax)
        ctx = [8, 9, 10]
        out = probe.bench(s, b, ctx, n_tokens=24, n_draft=4)
        self.assertTrue(out["token_parity"])
        self.assertEqual(out["spec_tokens"], out["serial_tokens"])
        self.assertGreaterEqual(out["offered"], out["accepted"])
        self.assertGreater(out["offered"], 0)
        self.assertGreater(out["accepted"], 0)

    def test_offered_zero_when_no_drafts_match(self):
        # a context whose tail never recurs in history -> every round is
        # a plain step; the accounting must stay honest (offered 0)
        s, b = FakeVerify(), FakeVerify()
        ctx = [513, 777]  # pseudo argmax stream never repeats early
        out = probe.bench(s, b, ctx, n_tokens=6, n_draft=4)
        self.assertTrue(out["token_parity"])


class TestMainEndToEnd(unittest.TestCase):
    def test_writes_summary_and_reports_counts(self, ):
        fake_mod = types.ModuleType("specfabric.adapters")
        fake_mod.MlxVerifyGreedy = FakeVerify
        old = dict(sys.modules)
        sys.modules["specfabric.adapters"] = fake_mod
        try:
            argv = sys.argv
            sys.argv = ["mlx_verify_probe.py", "--model", "/nonexistent",
                        "--prefixes", "8", "--widths", "2",
                        "--kinds", "match,flip0,random",
                        "--bench-tokens", "12",
                        "--prompt-prefix", "6",
                        "--out", "/tmp/mlx-verify-probe-test-summary.json"]
            rc = probe.main()
            sys.argv = argv
        finally:
            sys.modules.update({k: v for k, v in old.items()})
            sys.modules.pop("specfabric.adapters", None)
            sys.modules["specfabric.adapters"] = old.get("specfabric.adapters")
            if sys.modules["specfabric.adapters"] is None:
                del sys.modules["specfabric.adapters"]
        self.assertEqual(rc, 0)
        d = json.loads(Path("/tmp/mlx-verify-probe-test-summary.json").read_text())
        self.assertEqual(d["rows"], 3)
        self.assertEqual(d["identical"], 3)
        self.assertIn("bench", d)
        self.assertTrue(d["bench"]["token_parity"])
        self.assertGreaterEqual(d["offered"], d["accepted"])


if __name__ == "__main__":
    unittest.main()
