"""run_spec_pipeline KV-accounting tests against a scripted fake worker.

The fake mailbox pair implements the worker's KV semantics in numpy:
VERIFY appends one row per fed token and answers per-position argmaxes,
FLAG_COMMIT drops `trim` trailing rows, a plain decode record appends one
row and emits one argmax. Argmaxes are a pure function of the whole KV
sequence, so any duplicated or missing row changes the emitted stream.

Two invariants pin the accounting:
  * target/drafter KV after each round holds every committed token's row
    except the newest emitted one (pos == len(tokens) - 1)
  * emitted tokens always equal the serial-greedy chain over the same
    argmax function (lossless by construction)
"""

import numpy as np

from layersplice import mailbox as mb
from layersplice.ls_bench import ModelDrafter, run_spec_pipeline

VOCAB = 512


def g(kv):
    """KV-sensitive fake argmax: any duplicated/missing row flips the output."""
    return int((sum(kv) * 7 + len(kv) * 13 + kv[-1] * 31) % VOCAB)


def serial_ref(prompt_ids, n_decode, fn=g):
    kv = list(prompt_ids)
    toks = [fn(kv)]
    for _ in range(n_decode - 1):
        kv.append(toks[-1])
        toks.append(fn(kv))
    return toks


class _In:
    """Driver->worker channel: records land on the model."""

    def __init__(self, model):
        self.model = model

    def produce(self, arr, flags=0, end=False):
        self.model.ingest(np.asarray(arr).reshape(-1), flags, end)


class _Out:
    """Worker->driver channel; `.ep` quacks like the endpoint for logits."""

    def __init__(self, model):
        self.model = model
        self.ep = self

    def consume(self, timeout_s):
        return self.model.next_emit(), 0

    def recv_frame(self, deadline_ns):
        gaps = self.model.next_gaps()
        return gaps.astype(np.float16).tobytes(), tuple(gaps.shape), 0, False


class FakeWorker:
    """KV-true spec-decode worker: append rows on ingest/verify, seq_rm on
    COMMIT, emit argmaxes over the live KV."""

    def __init__(self, fn=g, gap_script=None):
        self.kv = []
        self.fn = fn
        self.gap_script = list(gap_script or [])
        self.emits = []
        self.gaps = []
        self.ingest_log = []  # (tokens fed, kv snapshot BEFORE the record)

    def ingest(self, ids, flags, end):
        ids = [int(x) for x in ids]
        if flags & mb.FLAG_COMMIT:
            trim = ids[-1]
            if trim:
                self.kv = self.kv[:-trim]
            return
        self.ingest_log.append((list(ids), list(self.kv)))
        if flags & mb.FLAG_VERIFY:
            out = []
            for t in ids:
                self.kv.append(t)
                out.append(self.fn(self.kv))
            self.emits.append(np.array(out, dtype=np.uint32))
            if flags & mb.FLAG_SEND_LOGITS:
                self.gaps.append(
                    np.array(self.gap_script.pop(0) if self.gap_script
                             else [1.0] * len(ids), dtype=np.float64))
        else:
            self.kv.extend(ids)
            self.emits.append(np.array([self.fn(self.kv)], dtype=np.uint32))

    def next_emit(self):
        return self.emits.pop(0)

    def next_gaps(self):
        return self.gaps.pop(0)


def fake_drafter(fn=None):
    """A ModelDrafter wired to its own FakeWorker; returns (drafter, model)."""
    m = FakeWorker(fn=fn or g)
    return ModelDrafter(_In(m), _Out(m), draft_op=False), m


def run(prompt, n_decode, drafter=None, want_gaps=False, veto=None,
        tie_eps=0.5, probe_every=0, target=None):
    target = target or FakeWorker()
    chunks = [np.array(prompt, dtype=np.uint32)]
    tokens, *_ = run_spec_pipeline(
        _In(target), _Out(target), chunks, list(prompt), n_decode,
        n_draft=3, drafter=drafter, want_gaps=want_gaps,
        veto=veto, tie_eps=tie_eps, probe_every=probe_every)
    return tokens, target


class _Veto:
    def __init__(self, script):
        self.script = list(script)
        self.i = 0

    def decide(self, feats):
        v = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        return v


def test_spec_parity_no_guard_no_drafts():
    """Baseline: n-gram draft (no ModelDrafter), wide margins -> serial parity."""
    prompt = [3, 5, 8]
    want = serial_ref(prompt, 40)
    got, target = run(prompt, 40, want_gaps=True, tie_eps=0.0)
    assert got == want
    assert target.kv == prompt + want[:-1]


def test_tie_guard_keeps_serial_parity():
    """A verify argmax with margin < tie_eps is committed only after a serial
    mono decode. The COMMIT must also drop the row for the last emitted
    draft; otherwise the mono decode re-feeds it and every later argmax is
    computed over a duplicated row (lossless-ness broken)."""
    prompt = [3, 5, 8]
    n = 30
    want = serial_ref(prompt, n)
    # margins: every verify round's position 0 is a near-tie
    gap_script = [[0.1] + [1.0] * 3] * (n + 2)
    target = FakeWorker(gap_script=gap_script)
    drafter, _dmodel = fake_drafter()
    got, _ = run(prompt, n, drafter=drafter, want_gaps=True,
                 tie_eps=0.5, target=target)
    assert got == want
    # pos == len(tokens) - 1: every committed row but the newest emitted;
    # a final round may overshoot n_decode, so compare the prefix
    assert target.kv[:len(prompt) + n - 1] == prompt + want[:-1]


def test_veto_round_keeps_drafter_context():
    """A vetoed/probed round feeds the target's mono input row to the target
    only. The drafter must ingest the same anchor or its next draft() runs
    over a context missing that token."""
    prompt = [3, 5, 8]
    n = 24
    want = serial_ref(prompt, n)
    veto = _Veto([False, True, False, True] + [False] * 40)
    drafter, dmodel = fake_drafter()
    got, target = run(prompt, n, drafter=drafter, veto=veto)
    assert got == want
    assert target.kv[:len(prompt) + n - 1] == prompt + want[:-1]
    assert dmodel.kv[:len(prompt) + n - 1] == prompt + want[:-1]


def test_probe_round_keeps_drafter_context():
    prompt = [3, 5, 8]
    n = 24
    want = serial_ref(prompt, n)
    drafter, dmodel = fake_drafter()
    got, target = run(prompt, n, drafter=drafter, probe_every=4)
    assert got == want
    assert target.kv[:len(prompt) + n - 1] == prompt + want[:-1]
    assert dmodel.kv[:len(prompt) + n - 1] == prompt + want[:-1]
