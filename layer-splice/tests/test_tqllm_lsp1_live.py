"""Live raw-ID gate for ls-worker-tqllm: tqLLM's Flash-Next engine behind LSP1.

Missing inputs fail, and a skip is not a pass. A host without an NVIDIA GPU cannot
run this file and must not report it.

  TQLLM_SRC          a tqLLM tree at the pinned commit
  TQLLM_WORKER       ls-worker-tqllm, built from that tree with tqllm-ls-overlay.patch
  TQSERVE_BIN        the stock tqserve of the same commit: the untouched reference
  MODEL              a Flash-Next model
  MODEL2             optional: a second Flash-Next model, for a true cross-model refusal.
                     Without it the gate rebinds the exported state to another file name.
  TQSERVE_TOKENIZER  optional, handed to tqserve when its model needs one

Every arm runs on raw token ids with greedy decoding and no end-of-generation stop:

  commit  drafts around the true ids, so every trim depth runs, plus one deep trim.
          The continuation must equal a run that never trimmed.
  state   export, then import into fresh workers: the cursor, the first id after
          the import, and the refusals (a trim into the imported rows, another
          model, a truncated state, trailing bytes).
  reuse   a second turn on a resident worker equals one run on the whole text.
  parity  the worker against stock tqserve, prompt and continuation.

The prompts are fixed id lists, not tokenized text: the gate must not need a
tokenizer. The helpers take the worker binary and the true ids as arguments, so
native/test_tqllm_driver.py runs the same arms against a stand-in worker. Every
arm reports into one list, because a live run costs GPU time and should show all
its failures at once.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

import pytest

from layersplice.lsp1py import (
    LSP1_COMMIT,
    LSP1_DTYPE_U32,
    LSP1_END_OF_SESSION,
    LSP1_EXPORT_KV,
    LSP1_RESET,
    LSP1_VERIFY,
    Channel,
    channel_path,
    session_dir,
)

PINNED_COMMIT = "f8cbcba857c24e71af8cd0ac4ad5905a739627f4"
CONTEXT = 4096
STEPS = 64          # continuation ids every prompt is compared over
SPARE = 8           # extra ids a fresh run computes, for the drafts of a last block
DRAFTS = 4          # rows proposed after the anchor of a verify record
DEEP = DRAFTS + 1 + 3   # a trim past the block just kept and three rows before it
LOAD_S = 1800.0     # a model load and its first pass
REPLY_S = 300.0
TOKEN_CHANNEL = 1 << 20
STATE_CHANNEL = 1 << 20
REFUSED = 70        # the exit of a worker that stops instead of answering wrongly
FAILED = pytest.fail.Exception


def prompts():
    """The same id lists on every host, above the ids most vocabularies reserve."""
    return [random.Random(20261214 + seed).sample(range(1000, 32000), 96) for seed in range(5)]


def first_difference(want, got):
    """None when equal, else a line naming the first id that differs."""
    for i, (a, b) in enumerate(zip(want, got, strict=False)):
        if a != b:
            return f"id {i}: want {a}, got {b}"
    return None if len(want) == len(got) else f"length: want {len(want)}, got {len(got)}"


def send_bytes(ch, data):
    """State bytes as whole words in records no larger than the channel. The last
    record carries the end flag and is zero-padded."""
    cap = ch.capacity & ~3
    off = 0
    while True:
        take = min(cap, len(data) - off) if off < len(data) else 0
        rec = data[off:off + take].ljust((take + 3) & ~3, b"\0")
        off += take
        last = off >= len(data)
        ch.produce(rec, (len(rec) // 4, 0, 0), LSP1_EXPORT_KV, last)
        if last:
            return


class Worker:
    """One worker process and its channels, under a session of its own."""

    def __init__(self, binary, model, tag, *, state=None, kv_out=False, resident=False):
        self.session = f"tq-gate-{os.getpid()}-{tag}"
        self.resident = resident
        self.tok = self._channel("tok", TOKEN_CHANNEL)
        self.res = self._channel("res", TOKEN_CHANNEL)
        self.kv_out = self._channel("kvo", STATE_CHANNEL) if kv_out else None
        self.kv_in = self._channel("kvi", STATE_CHANNEL) if state is not None else None
        self.log = tempfile.TemporaryFile()     # noqa: SIM115 (open for the worker's life; stop() closes it)
        args = [binary, "--model", model, "--session", self.session, "--chan-in", "tok", "--chan-out", "res"]
        if self.kv_out:
            args += ["--chan-kv", "kvo"]
        if self.kv_in:
            args += ["--chan-kv-in", "kvi"]
        env = dict(os.environ)
        env.pop("LS_WORKER_RESIDENT", None)
        if resident:
            env["LS_WORKER_RESIDENT"] = "1"
        self.proc = subprocess.Popen(args, env=env, stdout=self.log, stderr=subprocess.STDOUT)
        if state is not None:
            send_bytes(self.kv_in, state)      # the worker drains the channel as this writes

    def _channel(self, name, capacity):
        return Channel.create(channel_path(self.session, name), name, capacity, LSP1_DTYPE_U32, 1)

    def stderr(self):
        self.log.flush()
        self.log.seek(0)
        return self.log.read().decode(errors="replace")

    def fail(self, what):
        pytest.fail(f"worker {self.session}: {what}\n{self.stderr()[-1500:]}")

    def send(self, ids, flags=0):
        self.tok.produce(struct.pack(f"<{len(ids)}I", *ids), (1, len(ids), 1), flags)

    def send_end(self):
        self.tok.produce(b"", (0, 0, 0), LSP1_END_OF_SESSION, True)

    def recv(self, n, timeout_s):
        """The next reply: its ids and flags. Fails when the worker stops or stays silent."""
        deadline = time.monotonic() + timeout_s
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                self.fail(f"no reply within {timeout_s:.0f} s")
            got = self.res.consume(min(left, 5.0))
            if got is None:
                if self.proc.poll() is not None:
                    self.fail(f"the worker stopped with exit {self.proc.returncode} before replying")
                continue
            break
        data, shape, rflags = got
        # The library sizes a record with no shape as one word. Those bytes are stale
        # and the ABI says not to read them: such a reply carries no ids.
        ids = [] if not any(shape) else list(struct.unpack(f"<{len(data) // 4}I", data))
        if len(ids) != n:
            self.fail(f"a reply of {len(ids)} ids where {n} rows were fed")
        if rflags & LSP1_VERIFY != LSP1_VERIFY and not rflags & LSP1_END_OF_SESSION:
            self.fail(f"a reply with neither the verify nor the end flag: {rflags:#x}")
        return ids, rflags

    def wait(self, code, timeout_s, needle=None):
        """The worker must stop with `code`; `needle` must be on its stderr."""
        try:
            self.proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            self.fail(f"still running after {timeout_s:.0f} s, want exit {code}")
        if self.proc.returncode != code:
            self.fail(f"exit {self.proc.returncode}, want {code}")
        if needle and needle not in self.stderr():
            self.fail(f"exit {code} without '{needle}' on stderr")

    def stop(self):
        """End the session, reap the worker, and remove the session files. A worker
        that already stopped is left as it is: its caller looked at the exit."""
        try:
            if self.proc.poll() is None:
                # Producing into a channel nobody acknowledges never returns, so the
                # end record goes from a thread: a stuck worker must not hang the gate.
                sender = threading.Thread(target=self.send_end, daemon=True)
                sender.start()
                sender.join(30.0)
                if self.resident and not sender.is_alive():
                    self.recv(0, REPLY_S)      # a resident worker answers, then stays up
                    self.proc.terminate()
                try:
                    self.proc.wait(REPLY_S)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
                    self.unless_unwinding("still running after the end of the session")
                if self.proc.returncode not in (0, -15):
                    self.unless_unwinding(f"exit {self.proc.returncode} at the end of the session")
        finally:
            for ch in (self.tok, self.res, self.kv_out, self.kv_in):
                if ch:
                    ch.close()
            self.log.close()
            shutil.rmtree(session_dir(self.session).decode(), ignore_errors=True)

    def unless_unwinding(self, what):
        """Fail, unless an error is already on its way out: that one says more."""
        if sys.exc_info()[0] is None:
            self.fail(what)


def reset(worker):
    worker.send([0xFFFFFFFF], LSP1_COMMIT | LSP1_RESET)      # a control record: no reply


_load_s = [LOAD_S]      # the first load sets it: later waits are bounded by what this host showed


def prompt(worker, ids):
    """The first record. Its last id is the first continuation token."""
    started = time.monotonic()
    worker.send(ids, LSP1_VERIFY)
    last = worker.recv(len(ids), _load_s[0])[0][-1]
    _load_s[0] = max(120.0, 3.0 * (time.monotonic() - started))
    return last


def step(worker, token, flags=LSP1_VERIFY):
    """Feed one consumed row. The reply is the greedy id after it."""
    worker.send([token], flags)
    ids, rflags = worker.recv(1, REPLY_S)
    return ids[0], rflags


def fresh_run(worker, prompt_ids, steps):
    """`steps` greedy ids after the prompt, one row a record."""
    token = prompt(worker, prompt_ids)
    out = [token]
    for _ in range(steps - 1):
        token = step(worker, token)[0]
        out.append(token)
    reset(worker)
    return out


def commit_run(worker, prompt_ids, want, steps):
    """Drafts around the true ids, so every trim depth runs, and one deep trim.
    Returns the continuation and the trim counts that ran."""
    out = [prompt(worker, prompt_ids)]      # its last id is the pending row
    trims = []
    wrong = 0                               # the draft made wrong, 1..DRAFTS; 0: none
    while len(out) < steps:
        if DEEP not in trims and trims and len(out) > DEEP:
            worker.send([DEEP], LSP1_COMMIT)             # a control record: no reply
            del out[-DEEP:]                              # the pending row is the id at the new cursor
            trims.append(DEEP)
            continue
        drafts = [want[len(out) + j] for j in range(DRAFTS)]      # the true next ids
        wrong = (wrong + 1) % (DRAFTS + 1)
        if wrong:
            drafts[wrong - 1] += 1 if drafts[wrong - 1] < 31999 else -1
        worker.send([out[-1], *drafts], LSP1_VERIFY)
        r = worker.recv(DRAFTS + 1, REPLY_S)[0]
        m = next((j for j in range(1, DRAFTS + 1) if drafts[j - 1] != r[j - 1]), DRAFTS + 1)
        if m != (wrong or DRAFTS + 1):
            pytest.fail(f"the engine rejected draft {m}; the wrong one is {wrong or 'none'}")
        n = DRAFTS + 1 - m
        worker.send([n], LSP1_COMMIT)                    # a control record: no reply
        trims.append(n)
        out += [*drafts[:m - 1], r[m - 1]]               # the accepted drafts and the correction
    reset(worker)
    return out, trims


def reuse_run(worker, first, second, turn):
    """Turn 1 ends its session; turn 2 goes on from the same engine."""
    token = prompt(worker, first)
    out1 = [token]
    for i in range(turn - 1):
        token, flags = step(worker, token, LSP1_VERIFY | (LSP1_END_OF_SESSION if i == turn - 2 else 0))
        out1.append(token)
    if not flags & LSP1_END_OF_SESSION or worker.proc.poll() is not None:
        pytest.fail("the worker did not stay up across the end of turn 1")
    worker.send([out1[-1], *second], LSP1_VERIFY)      # the pending row, then the rows of turn 2
    out2 = [worker.recv(1 + len(second), REPLY_S)[0][-1]]
    while len(out2) < turn:
        out2.append(step(worker, out2[-1])[0])
    reset(worker)
    return out1, out2


def export_state(worker, token):
    """Feed `token`, ask for the state after it, and read the state. The worker then exits."""
    box = []

    def reader():
        try:
            box.append(recv_bytes(worker.kv_out))
        except Exception as exc:                        # reported by the caller
            box.append(exc)

    threading.Thread(target=reader, daemon=True).start()
    worker.send([token], LSP1_VERIFY | LSP1_EXPORT_KV)
    first = worker.recv(1, REPLY_S)[0][0]
    deadline = time.monotonic() + REPLY_S
    while not box and worker.proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    time.sleep(0.5)                                     # the last records may still be in flight
    if not box:
        worker.fail("the worker left no state on its channel")
    worker.proc.wait(REPLY_S)
    if worker.proc.returncode != 0:
        worker.fail(f"exit {worker.proc.returncode} after the export")
    worker.res.close()
    if isinstance(box[0], Exception):
        pytest.fail(f"worker {worker.session}: the state did not arrive: {box[0]}")
    return first, box[0]


def recv_bytes(ch):
    out = bytearray()
    while True:
        got = ch.consume(REPLY_S)
        if got is None:
            raise TimeoutError(f"no state record within {REPLY_S:.0f} s")
        out += got[0]
        if got[2] & LSP1_END_OF_SESSION:
            return bytes(out)


def refused(worker, needle=None):
    """True when the worker stops with the refusal exit; else a line saying why not.
    A worker that did not refuse is killed at once: it holds the GPU."""
    try:
        worker.wait(REFUSED, _load_s[0], needle)
    except (FAILED, AssertionError) as exc:
        return str(exc).splitlines()[0]
    finally:
        if worker.proc.poll() is None:
            worker.proc.kill()
            worker.proc.wait()
    return True


def other_model_state(blob):
    """The same state bound to another model, same length.

    The engine states its model in the state's layout text, "|model=<file>:<bytes>".
    The stand-in states it as eight bytes after its magic. Neither format carries a
    digest, so the blob stays well-formed and the worker refuses on the binding alone.
    """
    out = bytearray(blob)
    if blob.count(b"|model=") == 1:
        i = blob.index(b"|model=") + len(b"|model=")
        out[i] = ord("X") if out[i] != ord("X") else ord("Y")      # another file name
        return bytes(out)
    if len(out) >= 12 and out[:4] == b"GFSL":
        out[4] ^= 1
        return bytes(out)
    raise AssertionError("the state names its model in a form this gate does not know")

def state_arm(binary, model, model2, prompt_ids, want):
    """Export after four consumed rows, then import into fresh workers.
    Returns the problems found; empty means every check held."""
    bad = []
    w = Worker(binary, model, "export", kv_out=True)
    try:
        token = prompt(w, prompt_ids)
        for _ in range(3):
            token = step(w, token)[0]
        first, state = export_state(w, token)
    finally:
        w.stop()
    if first != want[4]:
        bad.append(f"state: the id before the export is {first}, want {want[4]}")

    # The imported rows count as the prompt: a trim may not reach into them.
    w = Worker(binary, model, "cursor-before", state=state)
    try:
        w.send([1], LSP1_COMMIT)
        why = refused(w, "prompt")
    finally:
        w.stop()
    if why is not True:
        bad.append(f"state: a trim of one row right after the import was not refused: {why}")

    w = Worker(binary, model, "cursor-after", state=state)
    try:
        after = step(w, want[4])[0]
        w.send([2], LSP1_COMMIT)
        why = refused(w, "prompt")
    finally:
        w.stop()
    if after != want[5]:
        bad.append(f"state: the first id after the import is {after}, want {want[5]}")
    if why is not True:
        bad.append(f"state: a trim of two rows after one fed row was not refused: {why}")

    # A trim of the fed row puts the cursor back on the imported position.
    w = Worker(binary, model, "continue", state=state)
    try:
        out = [step(w, want[4])[0]]
        w.send([1], LSP1_COMMIT)
        out.append(step(w, want[4])[0])                  # the same row again, from the same position
        while len(out) < STEPS:
            out.append(step(w, out[-1])[0])
    finally:
        w.stop()
    # One row was fed twice, on purpose: its id is the first two, then the run goes on.
    diff = first_difference([want[5], want[5], *want[6:6 + STEPS - 2]], out)
    if diff:
        bad.append(f"state: the continuation after the import differs, {diff}")

    # Another model without a second 78 GiB download: the same state, bound to another file.
    cases = [("another model", model, other_model_state(state), "import"),
             ("a truncated state", model, state[:-8], None),
             ("trailing bytes", model, state + bytes(8), "trailing")]
    if model2:
        cases.append(("a second model", model2, state, "import"))
    for tag, model_, state_, needle in cases:
        w = Worker(binary, model_, "refuse", state=state_)
        try:
            why = refused(w, needle)
        finally:
            w.stop()
        if why is not True:
            bad.append(f"state: {tag} was not refused: {why}")
    return bad


def native_ids(serve, model, tokenizer, lists, steps):
    """The stock server's ids for every prompt, greedy, no end-of-generation stop."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    args = [serve, "--model", model, "--host", "127.0.0.1", "--port", str(port), "--context", str(CONTEXT),
            "--draft-max", "1"]                          # the smallest depth the server accepts
    if tokenizer:
        args += ["--tokenizer", tokenizer]
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
        try:
            return _ask_tqserve(proc, log, port, lists, steps)
        finally:
            proc.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()


def _ask_tqserve(proc, log, port, lists, steps):
    """Every prompt's ids from a running stock server, once it answers /health."""
    health = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + LOAD_S
    while True:
        log.seek(0)
        if proc.poll() is not None:
            tail = log.read().decode(errors="replace")[-1500:]
            pytest.fail(f"tqserve stopped with exit {proc.returncode}\n{tail}")
        if time.monotonic() > deadline:
            pytest.fail("tqserve did not answer /health")
        try:
            with urllib.request.urlopen(health, timeout=5) as r:
                if r.status == 200:
                    break
        except OSError:
            time.sleep(1.0)
    out = []
    for ids in lists:
        body = {"prompt": ids, "max_tokens": steps, "ignore_eos": True, "return_token_ids": True}
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", method="POST",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=LOAD_S) as r:
            out.append(json.loads(r.read())["choices"][0]["token_ids"])
    return out


def _inputs():
    names = ("TQLLM_SRC", "TQLLM_WORKER", "TQSERVE_BIN", "MODEL")
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        pytest.fail(f"{', '.join(missing)} are required; missing inputs are a failure")
    src, worker, serve, model = (os.environ[n] for n in names)
    paths = [("TQLLM_WORKER", worker), ("TQSERVE_BIN", serve), ("MODEL", model)]
    if os.environ.get("MODEL2"):
        paths.append(("MODEL2", os.environ["MODEL2"]))
    for what, path in paths:
        if not os.path.exists(path):
            pytest.fail(f"{what} does not exist: {path}")
    head = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True)
    if head.returncode == 0 and head.stdout.strip() != PINNED_COMMIT:
        pytest.fail(f"{src} is at {head.stdout.strip()[:12]}, not {PINNED_COMMIT[:12]}")
    version = subprocess.run([serve, "--version"], capture_output=True, text=True)
    if version.returncode != 0 or PINNED_COMMIT[:12] not in version.stdout:
        pytest.fail(f"{serve} is not tqserve of {PINNED_COMMIT[:12]}: "
                    f"{version.stdout.strip()} {version.stderr.strip()}")


def test_live_raw_id_parity():
    _inputs()
    binary, model = os.environ["TQLLM_WORKER"], os.environ["MODEL"]
    model2 = os.environ.get("MODEL2", "")
    lists = prompts()
    native = native_ids(os.environ["TQSERVE_BIN"], model, os.environ.get("TQSERVE_TOKENIZER"),
                        lists, STEPS + SPARE)

    bad = []
    w = Worker(binary, model, "fresh")
    try:
        fresh = [fresh_run(w, p, STEPS + SPARE) for p in lists]
    finally:
        w.stop()

    w = Worker(binary, model, "commit")
    try:
        for i, (p, want) in enumerate(zip(lists, fresh, strict=True)):
            got, trims = commit_run(w, p, want, STEPS)
            diff = first_difference(want[:len(got)], got)
            if diff:
                bad.append(f"commit, prompt {i}: a trimmed run continues differently, {diff}")
            if not {0, 1, 2, 3, 4, DEEP} <= set(trims):
                bad.append(f"commit, prompt {i}: trim depths {sorted(set(trims))} ran, not 0..4 and {DEEP}")
    finally:
        w.stop()

    w = Worker(binary, model, "reuse", resident=True)
    try:
        pairs = list(zip(lists, lists[1:] + lists[:1], strict=True))
        reuse = [reuse_run(w, p, q, 8) for p, q in pairs]
        whole = [fresh_run(w, p + out1 + q, 8) for (p, q), (out1, _) in zip(pairs, reuse, strict=True)]
    finally:
        w.stop()
    for i, (a, b) in enumerate(zip(whole, [o2 for _, o2 in reuse], strict=True)):
        diff = first_difference(a, b)
        if diff:
            bad.append(f"reuse, prompt {i}: the second turn differs from one run on the whole text, {diff}")

    w = Worker(binary, model, "early")
    try:
        prompt(w, lists[0])
        w.send([1], LSP1_COMMIT)
        why = refused(w, "prompt")
    finally:
        w.stop()
    if why is not True:
        bad.append(f"a trim into the prompt was not refused: {why}")

    bad += state_arm(binary, model, model2, lists[0], fresh[0])

    for i, (ref, got) in enumerate(zip(native, fresh, strict=True)):
        if len(set(ref[:STEPS])) < 12:
            bad.append(f"parity, prompt {i}: stock tqserve continues with fewer than 12 distinct ids; "
                       "too flat to tell runs apart")
        diff = first_difference(ref, got)
        if diff:
            bad.append(f"parity, prompt {i}: the worker differs from stock tqserve, {diff}")

    if bad:
        pytest.fail("the tqLLM LSP1 gate failed:\n  " + "\n  ".join(bad))
