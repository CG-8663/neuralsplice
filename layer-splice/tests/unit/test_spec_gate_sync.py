# SPDX-License-Identifier: Apache-2.0
"""A plain target step must not leave a hole in the draft model's context.

The fake draft worker answers with the same function of its KV as the fake
target, so a drafter that holds every committed token is always right and one
that missed a token is always wrong. Before the fix the plain-step branch fed
the target only: the first vetoed or probe step cost the drafter its
acceptance for the rest of the request, and a gate calibrated on such a log
learned that plain steps predict losing rounds.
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


class _Target:
    def __init__(self):
        self.kv, self.out, self.ep = [], [], self

    def produce(self, arr, flags=0, end=False):
        rows = [int(x) for x in np.asarray(arr).reshape(-1)]
        if flags & mb.FLAG_COMMIT:
            del self.kv[len(self.kv) - rows[0]:]
            return
        amax = []
        for t in rows:
            self.kv.append(t)
            amax.append(_next(self.kv))
        self.out.append(np.array(amax if flags & mb.FLAG_VERIFY else amax[-1:], dtype=np.uint32))
        if flags & ls_bench.SEND_LOGITS:
            self.out.append(np.full(len(rows), 5.0, dtype=np.float16))

    def consume(self, _timeout):
        return self.out.pop(0), 0

    def recv_frame(self, _ns):
        g = self.out.pop(0)
        return g.tobytes(), g.shape, 0, False


class _DraftWorker:
    """Both channel ends of a draft worker, with the worker's KV semantics."""

    class info:
        capacity = 4 * 4    # four tokens a record: a long pause must catch up in pieces

    def __init__(self):
        self.kv, self.out, self.ep = [], [], self

    def produce(self, arr, flags=0, end=False):
        rows = [int(x) for x in np.asarray(arr).reshape(-1)]
        if flags & mb.FLAG_COMMIT:
            del self.kv[len(self.kv) - rows[0]:]
        elif flags & mb.FLAG_DRAFT:
            anchor, k = rows
            self.kv.append(anchor)
            props = []
            for i in range(k):
                props.append(_next(self.kv + props))
            self.kv += props[:-1]
            self.out.append(np.array(props, dtype=np.uint32))
        else:
            assert len(rows) * 4 <= max(self.info.capacity, len(PROMPT) * 4), "record wider than the channel"
            self.kv += rows
            self.out.append(np.array([_next(self.kv)], dtype=np.uint32))

    def consume(self, _timeout):
        return self.out.pop(0), 0

    def peek(self, _ns):
        return memoryview(self.out[0].tobytes()), False

    def ack(self):
        self.out.pop(0)


def _serial(n):
    kv = list(PROMPT)
    toks = [_next(kv)]
    while len(toks) < n:
        kv.append(toks[-1])
        toks.append(_next(kv))
    return toks


class _Every:
    """A gate that vetoes on a fixed pattern, to put plain steps between rounds."""

    def __init__(self, pattern):
        self.pattern, self.i = pattern, 0

    def decide(self, _feats):
        self.i += 1
        return self.pattern[(self.i - 1) % len(self.pattern)] == "M"


@pytest.mark.parametrize("pattern", ["SSM", "SM", "SMMMMMMMMM", "SSSMMM"])
@pytest.mark.parametrize("draft_op", [True, False])
def test_a_plain_step_keeps_the_drafter_on_the_committed_stream(pattern, draft_op):
    n = 60
    target, worker = _Target(), _DraftWorker()
    drafter = ls_bench.ModelDrafter(worker, worker, draft_op=draft_op)
    toks, _tp, _td, _gaps, spec = ls_bench.run_spec_pipeline(
        target, target, [PROMPT], PROMPT, n, n_draft=3, drafter=drafter, want_gaps=True, veto=_Every(pattern))
    assert toks == _serial(n)
    assert spec["vetoed"] > 0
    # a drafter that saw every committed token computes the target's own function
    assert spec["accepted"] == spec["offered"], f"drafter lost its context: {spec}"


def test_probe_steps_keep_the_drafter_on_the_committed_stream():
    n = 60
    target, worker = _Target(), _DraftWorker()
    toks, _tp, _td, _gaps, spec = ls_bench.run_spec_pipeline(
        target, target, [PROMPT], PROMPT, n, n_draft=3, drafter=ls_bench.ModelDrafter(worker, worker, draft_op=True),
        want_gaps=True, probe_every=4)
    assert toks == _serial(n)
    assert spec["vetoed"] > 0 and spec["accepted"] == spec["offered"]


def test_a_veto_is_never_decided_on_the_gate_s_own_vetoes():
    # #100: 492 of 504 panel vetoes were decided while the gate's last action was a veto. A plain step brings no
    # news about the drafter, so a gate that leaned on veto_run vetoed to the end of the request.
    n = 60
    always = ls_bench.MarginVeto([0.0] * len(ls_bench.MarginVeto.FEATS), 1.0, 0.0)
    target, worker = _Target(), _DraftWorker()
    toks, _tp, _td, _gaps, spec = ls_bench.run_spec_pipeline(
        target, target, [PROMPT], PROMPT, n, n_draft=3, drafter=ls_bench.ModelDrafter(worker, worker, draft_op=True),
        want_gaps=True, veto=always)
    assert toks == _serial(n)
    assert spec["vetoed"] > 0 and spec["offered"] > 0
    # every vetoed step is followed by a speculative round, which refreshes the gate's evidence
    assert spec["vetoed"] <= spec["rounds"] - spec["vetoed"] + 1, spec
