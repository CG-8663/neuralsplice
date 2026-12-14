"""Live gate test: worker_omlx over real SHM vs untouched BatchedEngine.

Runs the blueprint gate exactly:

    OMLX_SRC=$HOME/src/omlx MODEL=/path/checkpoint \
        python3 -m pytest -q -x layer-splice/tests/test_omlx_lsp1_live.py

The reference driver is a separate, untouched BatchedEngine.generate in
this process; raw token IDs are captured at scheduler output
(RequestOutput.output_token_ids), before any text conversion. The public
driver is the lsp1py.Channel wire protocol over real SHM. Missing
OMLX_SRC / MODEL inputs fail — they never skip.
"""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from layersplice import lsp1py  # noqa: E402

OMLX_SRC = os.environ.get("OMLX_SRC", "")
MODEL = os.environ.get("MODEL", "")

EXPORT_KV = 4
VERIFY = 8
COMMIT = 16
DRAFT = 32
RESET = 128
END_OF_SESSION = 1
UINT32_MAX = 0xFFFFFFFF

PROMPT_LEN = 128
GEN_LEN = 32
DRAFT_PREFIX = 24
HANDOFF_PREFIX = 40
HANDOFF_SUFFIX = 8


def _require_inputs():
    if not OMLX_SRC or not os.path.isdir(OMLX_SRC):
        pytest.fail("OMLX_SRC=<oMLX checkout> required")
    if not MODEL or not os.path.exists(MODEL):
        pytest.fail("MODEL=<checkpoint path> required")
    try:
        lsp1py.lib()
    except Exception as e:
        pytest.fail(f"liblsp1.so unavailable: {e}")


def _session(tag):
    return f"omlx-gate-{os.getpid()}-{tag}"


def _send(prod, ids, flags=0, end=False):
    arr = np.asarray(ids, dtype=np.uint32).reshape(1, -1, 1)
    prod.produce(arr.tobytes(), tuple(arr.shape), flags, end)


def _recv(cons, timeout_s=600.0):
    got = cons.consume(timeout_s)
    assert got is not None, "worker produced no record (timeout)"
    data, shape, flags = got
    return (np.frombuffer(data, dtype=np.uint32).reshape(shape),
            flags & ~END_OF_SESSION, bool(flags & END_OF_SESSION))


class Driver:
    """Producer/consumer pair for one worker over real SHM."""

    def __init__(self, session):
        self.session = session
        self.inp = lsp1py.Channel.create(
            lsp1py.channel_path(session, "in"), "in",
            64 * 4096, lsp1py.LSP1_DTYPE_U32, 3)
        self.out = lsp1py.Channel.attach(session, "out", timeout_s=900)

    def send(self, ids, flags=0, end=False):
        _send(self.inp, ids, flags, end)

    def recv(self, timeout_s=600.0):
        return _recv(self.out, timeout_s)

    def serial(self, ids, n):
        """Feed prompt, then feed each emitted token back; stop on EOG."""
        self.send(ids)
        arr, flags, _ = self.recv()
        assert arr.shape == (1, 1, 1), f"emit shape {arr.shape}"
        seq = [int(arr.flat[0])]
        while len(seq) < n and not (flags >> 16):
            self.send([seq[-1]])
            arr, flags, _ = self.recv()
            seq.append(int(arr.flat[0]))
        return seq

    def verify(self, ids):
        self.send(ids, flags=VERIFY)
        arr, flags, _ = self.recv()
        return arr.reshape(-1), flags

    def draft(self, anchor, k):
        self.send([anchor, k], flags=DRAFT)
        arr, flags, _ = self.recv()
        assert arr.shape == (1, k, 1), f"draft emit {arr.shape}"
        return arr.reshape(-1), flags

    def commit(self, n):
        self.send([n], flags=COMMIT)

    def reset(self):
        self.send([UINT32_MAX], flags=COMMIT | RESET)

    def close(self):
        self.send([0], flags=0, end=True)


def _spawn_worker(session, extra=()):
    here = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [here, OMLX_SRC, env.get("PYTHONPATH", "")]).rstrip(":")
    fd, report = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    cmd = [sys.executable, "-m", "layersplice.worker_omlx",
           "--model", MODEL, "--session", session,
           "--chan-in", "in", "--chan-out", "out",
           "--report", report, "--omlx-src", OMLX_SRC] + list(extra)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    return proc, report


def _reap(proc, timeout=180):
    try:
        return proc.communicate(timeout=timeout)[0]
    except subprocess.TimeoutExpired:
        proc.kill()
        return proc.communicate()[0] + "\n[test] killed after timeout"


def _send_kv_frames(prod, frames):
    for f in frames:
        f = np.ascontiguousarray(f, dtype=np.uint16)
        prod.produce(f.tobytes(), tuple(f.shape), 0, False)
    prod.produce(np.zeros(1, dtype=np.uint16).tobytes(), (1,), 0, True)


class VerifySession:
    """Tracks committed cont index (i) and the pending emitted token."""

    def __init__(self, d, pre, cont):
        self.d, self.cont = d, cont
        d.send(pre)
        arr, _, _ = d.recv()
        self.i = 0
        self.pending = int(arr.flat[0])
        assert self.pending == cont[0]

    def verify_commit(self, drafts):
        inp = [self.pending, *list(drafts)]
        top, _ = self.d.verify(inp)
        j = 0
        while j < len(drafts) and int(top[j]) == int(inp[j + 1]):
            j += 1
        # top[:j] scores only the true prefix; positions past the first
        # rejection score a corrupt context and are not comparable.
        assert list(top[:j + 1]) == self.cont[self.i + 1:self.i + 2 + j], \
            "verify argmaxes diverge from the true greedy tail"
        self.d.commit(len(drafts) - j)
        self.i += 1 + j
        self.pending = int(top[j])
        assert self.pending == self.cont[self.i]
        return j

    def feed(self):
        self.d.send([self.pending])
        arr, _, _ = self.d.recv()
        self.i += 1
        self.pending = int(arr.flat[0])
        assert self.pending == self.cont[self.i]


@pytest.fixture(scope="module")
def refs():
    """One untouched BatchedEngine; references captured as raw ids."""
    _require_inputs()
    sys.path.insert(0, OMLX_SRC)
    from omlx.engine.batched import BatchedEngine
    from omlx.request import SamplingParams

    async def _collect():
        eng = BatchedEngine(MODEL)
        await eng.start()
        tok = eng._tokenizer
        text = ("The quick brown fox jumps over the lazy dog while the "
                "cat watches quietly from the windowsill. ")
        prompt = tok.encode(text)
        while len(prompt) < PROMPT_LEN:
            prompt += tok.encode(text)
        prompt = prompt[:PROMPT_LEN]
        greedy = SamplingParams(temperature=0.0, max_tokens=GEN_LEN,
                                ignore_eos=True)
        stoppy = SamplingParams(temperature=0.0, max_tokens=64)
        out = {
            "serial": (await eng._engine.generate(list(prompt), greedy)
                       ).output_token_ids,
            "eos": (await eng._engine.generate(list(prompt), stoppy)
                    ).output_token_ids,
        }
        out["alt"] = tok.encode("Write a haiku about static memory.")
        out["alt_gen"] = (await eng._engine.generate(
            list(out["alt"]), stoppy)).output_token_ids
        out["p2"] = tok.encode("Name three primary colors.")
        out["p2_gen"] = (await eng._engine.generate(
            list(out["p2"]), greedy)).output_token_ids
        out["pre"] = prompt[:DRAFT_PREFIX]
        out["cont"] = (await eng._engine.generate(
            list(prompt[:DRAFT_PREFIX]),
            SamplingParams(temperature=0.0, max_tokens=64,
                           ignore_eos=True))).output_token_ids
        out["hp"] = prompt[:HANDOFF_PREFIX]
        out["hcont"] = (await eng._engine.generate(
            list(prompt[:HANDOFF_PREFIX]),
            SamplingParams(temperature=0.0, max_tokens=HANDOFF_SUFFIX + 4,
                           ignore_eos=True))).output_token_ids
        return eng, tok, prompt, out

    eng, tok, prompt, out = asyncio.run(_collect())
    return {"eng": eng, "tok": tok, "prompt": prompt, "refs": out}


def test_serial_greedy_parity_and_eog(refs):
    g = refs
    sess = _session("serial")
    proc, report = _spawn_worker(sess)
    try:
        d = Driver(sess)
        seq = d.serial(g["prompt"], GEN_LEN)
        ref = g["refs"]["serial"]
        assert seq == ref, f"serial mismatch {seq[:8]} vs {ref[:8]}"
        assert len(seq) == len(ref) == GEN_LEN

        # Same prompt under the stop-bounded arm: EOS case, every raw id.
        d.reset()
        seq2 = d.serial(g["prompt"], 64)
        ref2 = g["refs"]["eos"]
        assert seq2 == ref2, \
            f"eos-arm mismatch len {len(seq2)} vs {len(ref2)}"

        # Repeat reset: a second reset then a third arm still matches.
        d.reset()
        seq3 = d.serial(g["prompt"], GEN_LEN)
        assert seq3 == ref, "repeat reset broke parity"
        d.close()
    finally:
        out = _reap(proc)
    assert proc.returncode == 0, out[-4000:]
    rep = json.load(open(report))
    assert rep["loader"] == "BatchedEngine.start"
    assert rep["executor"] == "get_mlx_executor"
    assert rep["engine_hash"] != "unknown"
    assert rep["model_sha256"] and rep["tokenizer_sha256"]
    assert rep["counters"]["argmaxes_emitted"] >= GEN_LEN
    assert rep["counters"]["resets"] == 2


def test_verify_commit_acceptance_matrix(refs):
    g = refs
    sess = _session("verify")
    proc, report = _spawn_worker(sess)
    cont = g["refs"]["cont"]
    try:
        d = Driver(sess)
        s = VerifySession(d, g["refs"]["pre"], cont)
        # K = 1, 3, 8 with full acceptance (true drafts).
        for k in (1, 3, 8):
            j = s.verify_commit(cont[s.i + 1:s.i + 1 + k])
            assert j == k, f"K={k}: expected full accept, got j={j}"
        # Partial acceptance: corrupt d3 of a K=4 verify -> j = 2.
        drafts = list(cont[s.i + 1:s.i + 5])
        drafts[2] += 1
        j = s.verify_commit(drafts)
        assert j == 2, f"partial accept expected j=2, got {j}"
        s.feed()
        # Zero acceptance: corrupt d1 -> j = 0, all K trimmed.
        drafts = list(cont[s.i + 1:s.i + 4])
        drafts[0] += 7
        j = s.verify_commit(drafts)
        assert j == 0, f"zero accept expected j=0, got {j}"
        s.feed()
        s.feed()
        d.close()
    finally:
        out = _reap(proc)
    assert proc.returncode == 0, out[-4000:]
    rep = json.load(open(report))
    assert rep["counters"]["verify_calls"] == 5
    assert rep["counters"]["commits"] == 5
    assert rep["counters"]["trims"] == 5


def test_draft_record_matches_serial(refs):
    g = refs
    sess = _session("draft")
    proc, report = _spawn_worker(sess)
    cont = g["refs"]["cont"]
    try:
        d = Driver(sess)
        d.send(g["refs"]["pre"])
        arr, _, _ = d.recv()
        pending = int(arr.flat[0])
        i = 0
        for k in (1, 3, 8):
            emit, _ = d.draft(pending, k)
            assert list(emit) == cont[i + 1:i + 1 + k], \
                f"draft K={k} mismatch {list(emit)} vs " \
                f"{cont[i + 1:i + 1 + k]}"
            # KV ends at drafts[-2]: feed the last draft back and check
            # the next argmax equals the serial continuation.
            d.send([int(emit[-1])])
            arr, _, _ = d.recv()
            pending = int(arr.flat[0])
            i += k + 1
            assert pending == cont[i]
        d.close()
    finally:
        out = _reap(proc)
    assert proc.returncode == 0, out[-4000:]
    rep = json.load(open(report))
    assert rep["counters"]["drafts_emitted"] == 3


def test_cancellation_then_clean_prompt(refs):
    g = refs
    sess = _session("cancel")
    proc, report = _spawn_worker(sess)
    cont = g["refs"]["cont"]
    try:
        d = Driver(sess)
        s = VerifySession(d, g["refs"]["pre"], cont)
        # Open a verify transaction, then abort it with RESET+COMMIT.
        d.verify([s.pending, *list(cont[1:4])])
        d.reset()
        # The aborted transaction must not corrupt the session: an
        # unrelated prompt decodes exactly like a fresh reference.
        seq = d.serial(g["refs"]["alt"], 64)
        assert seq == g["refs"]["alt_gen"], \
            "post-abort session diverged from a fresh reference"
        d.close()
    finally:
        out = _reap(proc)
    assert proc.returncode == 0, out[-4000:]
    rep = json.load(open(report))
    assert rep["counters"]["verify_calls"] == 1
    assert rep["counters"]["cancellations"] == 1
    assert rep["counters"]["resets"] == 1


def test_interleaved_sessions(refs):
    g = refs
    sa, sb = _session("ia"), _session("ib")
    pa, _ra = _spawn_worker(sa)
    pb, _rb = _spawn_worker(sb)
    try:
        da = Driver(sa)
        db = Driver(sb)
        # Interleave records across the two sessions; each must track.
        da.send(g["prompt"])
        db.send(g["refs"]["p2"])
        aa, _, _ = da.recv()
        ab, _, _ = db.recv()
        seqa = [int(aa.flat[0])]
        seqb = [int(ab.flat[0])]
        for _ in range(GEN_LEN - 1):
            da.send([seqa[-1]])
            db.send([seqb[-1]])
            aa, _, _ = da.recv()
            ab, _, _ = db.recv()
            seqa.append(int(aa.flat[0]))
            seqb.append(int(ab.flat[0]))
        assert seqa == g["refs"]["serial"], "session A diverged"
        assert seqb == g["refs"]["p2_gen"], "session B diverged"
        da.close()
        db.close()
    finally:
        outa = _reap(pa)
        outb = _reap(pb)
    assert pa.returncode == 0, outa[-4000:]
    assert pb.returncode == 0, outb[-4000:]


def test_kv_handoff_across_processes(refs):
    g = refs
    sa, sb = _session("kva"), _session("kvb")
    pa, ra = _spawn_worker(sa, extra=["--chan-kv", "kv"])
    try:
        da = Driver(sa)
        kv = lsp1py.Channel.attach(sa, "kv", timeout_s=900)
        # Ingest the prefix and export dense KV on the same record.
        da.send(g["refs"]["hp"], flags=EXPORT_KV)
        arr, _, _ = da.recv()
        assert int(arr.flat[0]) == g["refs"]["hcont"][0]
        frames = []
        while True:
            got = kv.consume(600.0)
            assert got is not None, "kv stream stalled"
            data, shape, flags = got
            if flags & END_OF_SESSION:
                break
            frames.append(np.frombuffer(data, dtype=np.uint16)
                          .reshape(shape))
        assert len(frames) >= 2 and len(frames) % 2 == 0, \
            f"expected K/V frame pairs, got {len(frames)}"
        _hkv, T, _d = frames[0].shape
        assert T == HANDOFF_PREFIX, f"exported T={T}, want {HANDOFF_PREFIX}"

        # Hand the stream to a fresh consumer process: spawn B first so its
        # _import_kv drains kvin while the driver produces (lsp1 records are
        # single-slot: produce blocks until the previous record is acked).
        kvin = lsp1py.Channel.create(
            lsp1py.channel_path(sb, "kvin"), "kvin",
            1 << 26, lsp1py.LSP1_DTYPE_BF16, 3)
        pb, rb = _spawn_worker(sb, extra=["--chan-kv-in", "kvin"])
        _send_kv_frames(kvin, frames)
        try:
            db = Driver(sb)
            # Next logits immediately after restore: feed the last prefix
            # token's successor (A's first emitted token) -> matches A.
            db.send([g["refs"]["hcont"][0]])
            arr, _, _ = db.recv()
            assert int(arr.flat[0]) == g["refs"]["hcont"][1]
            # And after another trim: roll back one row, re-ingest the
            # same token -> identical next logits again.
            db.commit(1)
            db.send([g["refs"]["hcont"][0]])
            arr, _, _ = db.recv()
            assert int(arr.flat[0]) == g["refs"]["hcont"][1], \
                "post-trim logits diverge"
            # Suffix continuation stays bit-identical to the reference.
            seq = [g["refs"]["hcont"][1]]
            for _ in range(HANDOFF_SUFFIX):
                db.send([seq[-1]])
                arr, _, _ = db.recv()
                seq.append(int(arr.flat[0]))
            assert seq == g["refs"]["hcont"][1:HANDOFF_SUFFIX + 2]
            db.close()
        finally:
            outb = _reap(pb)
        assert pb.returncode == 0, outb[-4000:]
        rep_b = json.load(open(rb))
        assert rep_b["counters"]["kv_import_layers"] > 0
        da.close()
    finally:
        outa = _reap(pa)
    assert pa.returncode == 0, outa[-4000:]
    rep_a = json.load(open(ra))
    assert rep_a["counters"]["kv_export_layers"] > 0
    assert rep_a["counters"]["kv_export_bytes"] > 0

    # Archive the receipt next to the repo's other LSP1 evidence.
    day = time.strftime("%Y-%m-%d")
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    out_dir = os.path.join(root, "receipts", f"{day}-omlx-lsp1")
    os.makedirs(out_dir, exist_ok=True)
    receipt = {
        "model": MODEL, "omlx_src": OMLX_SRC,
        "worker_report": rep_a, "import_report": rep_b,
        "kv_frames": len(frames), "kv_shape": [int(x) for x in frames[0].shape],
        "parity": "raw token ids, untruncated",
    }
    with open(os.path.join(out_dir, "receipt.json"), "w") as f:
        json.dump(receipt, f, indent=1)
