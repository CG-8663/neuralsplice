# SPDX-License-Identifier: Apache-2.0
"""run_spec_pipeline's near-tie guard must stay token-identical to serial
greedy decode.

The fake target follows the llamacpp verify worker's COMMIT semantics
(the trim count drops that many trailing KV rows) and its argmax depends on
the whole KV, so a single extra or missing row changes the stream. Before
the fix, the guard trimmed one row too few and the serial decode re-fed a
token that was still in the KV: the stream diverged at the first guarded
round.
"""

import hashlib

import numpy as np
import pytest

from layersplice import ls_bench
from layersplice import mailbox as mb

V = 50
PROMPT = [3, 1, 4, 1, 5, 9, 2, 6, 3, 1, 4, 1, 5, 9]


def _next(kv):
    return int(hashlib.sha256(np.array(kv, dtype=np.uint32).tobytes()).digest()[0]) % V


def _gap(kv):
    # every third position is a near tie, so the guard fires often
    return 0.1 if len(kv) % 3 == 0 else 2.0


class _Ep:
    def __init__(self, target):
        self.target = target

    def recv_frame(self, _ns):
        g = np.array(self.target.pending_gaps, dtype=np.float16)
        return g.tobytes(), g.shape, 0, False


class _Target:
    """Driver-in and stage-out endpoints of one fake verify worker."""

    def __init__(self):
        self.kv = []
        self.out = []
        self.pending_gaps = []
        self.ep = _Ep(self)

    def produce(self, arr, flags=0, end=False):
        rows = [int(x) for x in np.asarray(arr).reshape(-1)]
        if flags & mb.FLAG_COMMIT:
            n = rows[0]
            assert n <= len(self.kv), "commit trim underflow"
            del self.kv[len(self.kv) - n:]
            return
        amax, gaps = [], []
        for t in rows:
            self.kv.append(t)
            amax.append(_next(self.kv))
            gaps.append(_gap(self.kv))
        if flags & mb.FLAG_VERIFY:
            self.out.append(np.array(amax, dtype=np.uint32))
            self.pending_gaps = gaps
        else:
            self.out.append(np.array(amax[-1:], dtype=np.uint32))

    def consume(self, _timeout):
        return self.out.pop(0), 0


def _serial(prompt, n):
    kv = list(prompt)
    toks = [_next(kv)]
    while len(toks) < n:
        kv.append(toks[-1])
        toks.append(_next(kv))
    return toks


@pytest.mark.parametrize("n_draft", [1, 2, 3, 4])
def test_tie_guard_matches_serial_decode(n_draft):
    n = 40
    t = _Target()
    toks, _tp, _td, _gaps, spec = ls_bench.run_spec_pipeline(
        t, t, [PROMPT], PROMPT, n, n_draft=n_draft, drafter=None, want_gaps=True)
    assert spec["tie_guarded"] > 0, "the guard must fire for this test to mean anything"
    ref = _serial(PROMPT, n)
    first = next((i for i, (a, b) in enumerate(zip(toks, ref, strict=False)) if a != b), None)
    assert toks == ref, f"diverges at token {first}; tie_guarded={spec['tie_guarded']}"
    # the worker holds every emitted token except the last, which the next round feeds
    assert t.kv == PROMPT + toks[:-1]
