"""KV checkpoint rewind: caches that cannot trim (iSWA rotating windows,
recurrent state) must restore the committed-boundary snapshot instead of
re-evaling the whole prefix — the O(T)-per-step reset that made verify
and draft quadratic on those models. Fakes mimic the mlx_lm cache
contract: is_trimmable() flips false once a RotatingKVCache wraps, and
deepcopy(prompt_cache) is the upstream snapshot idiom."""

import sys
import types
import unittest
from unittest import mock

from specfabric.adapters import MlxLocalDraft, MlxVerifyGreedy
from specfabric.protocol import VocabFingerprint


class _PlainCache:
    """KVCache-shaped: always trimmable."""

    def __init__(self):
        self.offset = 0
        self.buf = []

    def is_trimmable(self):
        return True

    def trim(self, n):
        n = min(self.offset, n)
        self.offset -= n
        if n:
            del self.buf[len(self.buf) - n :]

    def feed(self, toks):
        self.buf.extend(toks)
        self.offset += len(toks)


class _RotatingCache:
    """RotatingKVCache-shaped: trimmable until the window wraps, then the
    evicted prefix is gone — is_trimmable() reports offset < max_size."""

    def __init__(self, max_size):
        self.max_size = max_size
        self.offset = 0
        self.buf = []

    def is_trimmable(self):
        return self.offset < self.max_size

    def trim(self, n):
        n = min(self.offset, n)
        self.offset -= n
        if n:
            del self.buf[len(self.buf) - n :]

    def feed(self, toks):
        for t in toks:
            self.buf.append(t)
            self.offset += 1
            if len(self.buf) > self.max_size:
                self.buf.pop(0)


class _Top2:
    def __init__(self, scores):
        self._s = scores

    def __getitem__(self, idx):
        if isinstance(idx, tuple):  # [:, :2]
            return self
        pair = sorted(range(len(self._s[idx])), key=lambda t: self._s[idx][t])[:2]

        class Row:
            def tolist(self):
                return pair

        return Row()


class _Logits:
    """The logits[0, j, t] / logits[0] surface verify() reads."""

    def __init__(self, scores):
        self._s = scores  # [row][vocab]

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            _, j, t = idx
            if isinstance(t, slice):
                return _Logits([self._s[j][t]])
            return self._s[j][t]
        return self

    def __neg__(self):
        return _Logits([[-v for v in row] for row in self._s])


def _fake_mx(state):
    core = types.ModuleType("mlx.core")

    class ArgmaxOut:
        def __init__(self, ids):
            self._ids = ids

        def tolist(self):
            return self._ids

        def item(self):
            return self._ids[0]

    def argmax(logits, axis=-1):
        return ArgmaxOut([max(range(len(r)), key=lambda t: r[t]) for r in logits._s])

    def logsumexp(logits, axis=-1):
        import math

        return [
            max(r) + math.log(sum(math.exp(v - max(r)) for v in r)) for r in logits._s
        ]

    def argpartition(logits, kth=1, axis=-1):
        return _Top2(logits._s)

    def array(rows):
        state["fed_rows"].append(list(rows[0]))
        return rows[0]

    core.array = array
    core.argmax = argmax
    core.logsumexp = logsumexp
    core.argpartition = argpartition
    mlx = types.ModuleType("mlx")
    mlx.core = core
    return {"mlx": mlx, "mlx.core": core}


def _make_verify(caches, state, argmax_token=42, scores_fn=None):
    """A MlxVerifyGreedy without the mlx imports: real verify(), fake
    model + caches. The model feeds each forwarded token into every
    cache; scores_fn(n_rows) -> [[vocab scores], ...] overrides the
    default argmax_token scores."""
    v = MlxVerifyGreedy.__new__(MlxVerifyGreedy)
    v._cache = caches
    v._fed = []
    v._ckpt = None
    v._ckpt_len = 0
    v._max_kv = 0
    v.vocab = VocabFingerprint(1000, 7)
    v.name = "fake-verify"

    def model(rows, cache=None):
        for c in cache:
            c.feed(rows)
        if scores_fn is not None:
            return _Logits(scores_fn(len(rows)))
        return _Logits([[0.0] * argmax_token + [1.0] for _ in rows])

    v._model = model
    return v


def _make_draft(caches, state, argmax_token=42):
    d = MlxLocalDraft.__new__(MlxLocalDraft)
    d._cache = caches
    d._fed = []
    d._ckpt = None
    d._ckpt_len = 0
    d._depth = 4
    d._max_kv = 0
    d._tokenizer = mock.Mock()
    d.vocab = VocabFingerprint(1000, 7)
    d.name = "fake-draft"

    def model(rows, cache=None):
        for c in cache:
            c.feed(rows)
        # draft reads argmax over the last row only
        return _Logits([[0.0] * argmax_token + [1.0] for _ in rows])

    d._model = model
    return d


class TestVerifyCheckpoint(unittest.TestCase):
    def test_plain_cache_trims_and_never_snapshots(self):
        state = {"fed_rows": []}
        with mock.patch.dict(sys.modules, _fake_mx(state)):
            v = _make_verify([_PlainCache()], state)
            v.verify([1, 2, 3], [9, 8])
            self.assertIsNone(v._ckpt)
            state["fed_rows"].clear()
            v.verify([1, 2, 3, 9, 8], [7])  # committed prefix extended
            # rewind trims the speculative rows, then re-feeds the committed
            # boundary/tail serially before the next verify batch — no
            # re-feed of [1,2]
            self.assertEqual(state["fed_rows"], [[3], [9], [8, 7]])
            self.assertIsNone(v._ckpt)

    def test_wrapped_rotating_restores_checkpoint_not_refill(self):
        state = {"fed_rows": []}
        with mock.patch.dict(sys.modules, _fake_mx(state)):
            rot = _RotatingCache(max_size=6)
            v = _make_verify([rot], state)
            v.verify([1, 2, 3, 4], [9, 8, 7])  # committed 3, rows 4 -> offset 7 >= 6
            self.assertIsNotNone(v._ckpt)
            self.assertEqual(v._ckpt_len, 3)
            self.assertFalse(rot.is_trimmable())
            state["fed_rows"].clear()
            v.verify([1, 2, 3, 4, 9, 42], [5])  # emitted 9,42; drafted 5
            # rewind restores the ckpt (covers [1,2,3]); the new committed
            # tokens are re-fed serially before the next row batch
            self.assertEqual(state["fed_rows"], [[4], [9], [42, 5]])

    def test_full_accept_window_refeeds_committed_gap_one_token_per_forward(self):
        """A full-accept round at depth >= 8 commits more tokens than the old
        fixed bound: the next verify's refeed region is every committed
        batched-fed token, and each must go back one token per forward —
        plain step() decode's shape — not one chunked prompt fill."""
        state = {"fed_rows": []}
        with mock.patch.dict(sys.modules, _fake_mx(state)):
            v = _make_verify([_PlainCache()], state)
            drafted = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]  # depth-10 window
            v.verify([1, 2, 3], drafted)
            committed = [3] + drafted  # every draft accepted
            state["fed_rows"].clear()
            v.verify([1, 2] + committed + [42], [77])
            # gap = the 10 committed batched-fed tokens + prompt tail: all
            # re-fed solo before the next verify row batch
            self.assertEqual(
                state["fed_rows"],
                [[t] for t in committed] + [[42, 77]],
            )

    def test_stale_checkpoint_resets(self):
        state = {"fed_rows": []}
        with mock.patch.dict(sys.modules, _fake_mx(state)):
            rot = _RotatingCache(max_size=6)
            v = _make_verify([rot], state)
            v.verify([1, 2, 3, 4], [9, 8, 7])
            self.assertIsNotNone(v._ckpt)
            state["fed_rows"].clear()

            def fake_reset():  # mlx_lm.make_prompt_cache in the real method
                v._cache = [_RotatingCache(max_size=6)]
                v._fed = []
                v._ckpt = None
                v._ckpt_len = 0

            v._reset_cache = fake_reset
            # new session: divergence before the checkpoint's prefix —
            # ckpt_len 3 > keep 1, so a full reset + re-eval is the
            # honest answer
            v.verify([1, 99, 3, 4], [8])
            self.assertEqual(state["fed_rows"], [[1], [99], [3], [4, 8]])
            self.assertIsNone(v._ckpt)  # stale snapshot dropped, not restored

    def test_checkpoint_needed_cases(self):
        v = MlxVerifyGreedy.__new__(MlxVerifyGreedy)
        v._cache = [_PlainCache()]
        self.assertFalse(v._checkpoint_needed(10))
        rot = _RotatingCache(max_size=8)
        rot.feed([1, 2, 3])
        v._cache = [rot]
        self.assertFalse(v._checkpoint_needed(4))  # 3+4 < 8 stays trimmable
        self.assertTrue(v._checkpoint_needed(5))  # 3+5 == max_size wraps
        rot.feed([4] * 5)  # now wrapped
        self.assertTrue(v._checkpoint_needed(1))


def _scores(winner, runner_up, top, second, vocab=1000):
    """One vocab row: `winner` at `top`, `runner_up` at `second`, rest 0."""
    row = [0.0] * vocab
    row[winner] = top
    row[runner_up] = second
    return row


class TestNearTiePolicy(unittest.TestCase):
    """Pin the near-tie contract: the recheck margin sits at ~2x the
    measured ~0.07 logit noise, so a decisive top-2 margin keeps its
    argmax (no canonical lowest-id override), step() is always the
    model's true greedy token, and a genuinely tied row emits the
    serially replayed argmax — what step() emits at that conditioning.
    """

    def test_decisive_margin_keeps_true_argmax(self):
        state = {"fed_rows": []}
        with mock.patch.dict(sys.modules, _fake_mx(state)):
            # argmax is the high-id 999 at ~0.5 margin — under the old
            # margin-1.0 canonical policy this row emitted runner-up 7.
            v = _make_verify([_PlainCache()], state,
                             scores_fn=lambda n: [_scores(999, 7, 5.0, 4.5)] * n)
            argmax, _ = v.verify([1, 2, 3], [9, 8])
            self.assertEqual(argmax, [999, 999, 999])
            self.assertEqual(v.tie_rechecks, 0)

    def test_step_returns_greedy_argmax_on_a_near_tie(self):
        state = {"fed_rows": []}
        with mock.patch.dict(sys.modules, _fake_mx(state)):
            # ~0.05 top-2 margin — a real tie — yet step() must emit the
            # argmax (999), never the lowest id (7).
            v = _make_verify([_PlainCache()], state,
                             scores_fn=lambda n: [_scores(999, 7, 5.0, 4.95)] * n)
            self.assertEqual(v.step([1, 2, 3]), 999)
            self.assertEqual(v.tie_rechecks, 0)

    def test_tied_row_emits_the_replayed_argmax_and_counts_flips(self):
        state = {"fed_rows": []}

        def scores(n):
            if n == 1:  # serial replay / step(): 7 wins decisively
                return [_scores(7, 999, 5.0, 4.9)]
            return [_scores(999, 7, 5.0, 4.95)] * n  # batched: a tie

        with mock.patch.dict(sys.modules, _fake_mx(state)):
            v = _make_verify([_PlainCache()], state, scores_fn=scores)
            argmax, _ = v.verify([1, 2, 3], [9, 8])
            # every row tied -> replayed serially -> solo argmax (7)
            self.assertEqual(argmax, [7, 7, 7])
            self.assertEqual(v.tie_rechecks, 3)
            self.assertEqual(v.tie_flips, 3)
            # and that is exactly what step() emits at the same point
            self.assertEqual(v.step([1, 2, 3]), 7)


class TestDraftCheckpoint(unittest.TestCase):
    def test_wrapped_rotating_restores_checkpoint_on_reject(self):
        state = {"fed_rows": []}
        with mock.patch.dict(sys.modules, _fake_mx(state)):
            rot = _RotatingCache(max_size=6)
            d = _make_draft([rot], state)
            d.propose([1, 2, 3, 4], 3, step_id=1)
            # committed [1,2,3] then loop feeds 4 + 2 draft rows -> offset 6
            self.assertIsNotNone(d._ckpt)
            self.assertEqual(d._ckpt_len, 3)
            self.assertFalse(rot.is_trimmable())
            state["fed_rows"].clear()
            d.propose([1, 2, 3, 4, 9], 3, step_id=2)  # diverged past slot 4
            # ckpt covers [1,2,3]; only the new committed token is re-fed
            # before the draft loop
            self.assertEqual(state["fed_rows"][0], [4])


if __name__ == "__main__":
    unittest.main()
