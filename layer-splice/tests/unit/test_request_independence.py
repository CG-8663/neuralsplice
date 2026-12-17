"""Cross-request KV independence — the COMMIT 0xFFFFFFFF contract.

The door resets a resident worker between requests; request #2's greedy
token stream must be bit-identical whether request #1 ran or not. Runs
against a real ls-worker-llamacpp + a small gguf (LS_LLAMACPP_BIN +
LS_TEST_GGUF env); skips otherwise.

Worker stderr/stdout MUST go to a drained sink (log file), never a PIPE
nobody reads: llama.cpp init logging fills the 64KB pipe buffer and the
worker wedges in write() before its consume loop — a silent hang.
"""

import os
import subprocess
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from layersplice import mailbox as mb  # noqa: E402

WORKER = os.environ.get(
    "LS_LLAMACPP_BIN",
    os.path.join(os.path.dirname(__file__), "..", "..", "native",
                 "ls-worker-llamacpp"))
MODEL = os.environ.get("LS_TEST_GGUF", "")
N_LAYERS = os.environ.get("LS_TEST_LAYERS", "0:28")

REQ_A = [151644, 872, 198, 13824, 11, 151645]          # chat-ish preamble A
REQ_B = [151644, 872, 198, 1510, 311, 279, 151645]     # different preamble B
N_DECODE = 4

need = pytest.mark.skipif(
    not (MODEL and os.path.isfile(WORKER) and os.path.isfile(MODEL)),
    reason="needs LS_LLAMACPP_BIN worker + LS_TEST_GGUF model")


def _spawn(sess, tmp_path):
    w_in = mb.ChannelWriter.create(sess, "cin", (1, 256), "u32")
    mb.ChannelWriter.create(sess, "cout", (1, 256), "u32")
    r_out = mb.ChannelReader.open(sess, "cout", timeout_s=120)
    log = open(tmp_path / f"{sess}.log", "w")
    p = subprocess.Popen(
        [WORKER, "--model", MODEL, "--layers", N_LAYERS,
         "--first", "--last",
         "--session", sess, "--chan-in", "cin", "--chan-out", "cout",
         "--n-ctx", "8192", "--n-gpu-layers", "0", "--threads", "8"],
        stdout=log, stderr=subprocess.STDOUT, text=True,
        env=dict(os.environ, LD_LIBRARY_PATH=":".join(filter(None, [
            os.environ.get("LS_LLAMA_LIBDIR", ""),
            os.environ.get("LD_LIBRARY_PATH", "")]))))
    time.sleep(6)
    if p.poll() is not None:
        log.close()
        raise RuntimeError(f"worker exited early: see {log.name}")
    return p, w_in, r_out, log


def _request(w_in, r_out, ids, n_decode):
    """Feed prompt, decode greedily, return the emitted token ids."""
    out = []
    arr = np.array([ids], dtype=np.uint32)
    w_in.send_frame(arr.tobytes(), tuple(arr.shape), 0)
    buf, *_ = r_out.recv_frame(int(120e9))
    out.append(int(np.frombuffer(buf, dtype=np.uint32)[0]))
    for _ in range(n_decode - 1):
        nxt = np.array([[out[-1]]], dtype=np.uint32)
        w_in.send_frame(nxt.tobytes(), tuple(nxt.shape), 0)
        buf, *_ = r_out.recv_frame(int(120e9))
        out.append(int(np.frombuffer(buf, dtype=np.uint32)[0]))
    return out


def _reset(w_in):
    rst = np.array([[0xFFFFFFFF]], dtype=np.uint32)
    w_in.send_frame(rst.tobytes(), tuple(rst.shape), mb.FLAG_COMMIT)


@need
def test_request2_identical_after_request1(tmp_path):
    """Req B after (req A + reset) == req B on a fresh worker."""
    tag = str(os.getpid())
    # worker 1: request A, boundary reset, request B
    p1, w_in, r_out, log1 = _spawn(f"reqind1{tag}", tmp_path)
    try:
        _request(w_in, r_out, REQ_A, N_DECODE)
        _reset(w_in)
        b_after_a = _request(w_in, r_out, REQ_B, N_DECODE)
    finally:
        p1.kill()
        p1.wait(timeout=15)
        log1.close()
    # worker 2: request B alone
    p2, w_in2, r_out2, log2 = _spawn(f"reqind2{tag}", tmp_path)
    try:
        b_alone = _request(w_in2, r_out2, REQ_B, N_DECODE)
    finally:
        p2.kill()
        p2.wait(timeout=15)
        log2.close()
    assert b_after_a == b_alone, (
        f"request-2 KV contaminated by request-1: {b_after_a} != {b_alone}")


def _run_sequence(requests, tmp_path, tag):
    """Spawn a worker, run (prompt, n_decode) requests with resets between,
    return the emitted ids per request."""
    p, w_in, r_out, log = _spawn(f"{tag}{os.getpid()}", tmp_path)
    try:
        results = []
        for i, (ids, n) in enumerate(requests):
            if i:
                _reset(w_in)
            results.append(_request(w_in, r_out, ids, n))
        return results
    finally:
        p.kill()
        p.wait(timeout=15)
        log.close()


@need
def test_request2_identical_prompt_after_reset(tmp_path):
    """Req2 == Req1 prompt: retained history covers it whole, so the LCP
    path must still ingest the last token for fresh logits."""
    seq = [(REQ_A, N_DECODE), (REQ_A, N_DECODE)]
    after = _run_sequence(seq, tmp_path, "reqident")
    fresh = _run_sequence(seq[:1], tmp_path, "reqidentf")
    assert after[1] == fresh[0], (
        f"repeated prompt after RESET diverged: {after[1]} != {fresh[0]}")


@need
def test_request2_prefix_of_history_after_reset(tmp_path):
    """Req2 is a strict prefix of retained history: same full-coverage LCP
    edge, must not emit a stale token."""
    prefix = REQ_A[:4]
    seq = [(REQ_A, N_DECODE), (prefix, N_DECODE)]
    after = _run_sequence(seq, tmp_path, "reqpref")
    fresh = _run_sequence(seq[1:], tmp_path, "reqpreff")
    assert after[1] == fresh[0], (
        f"prefix prompt after RESET diverged: {after[1]} != {fresh[0]}")


@need
def test_reset_sentinel_survives_roundtrip(tmp_path):
    """COMMIT 0xFFFFFFFF must not kill the worker, and decode resumes."""
    tag = str(os.getpid())
    p, w_in, r_out, log = _spawn(f"reqrst{tag}", tmp_path)
    try:
        _request(w_in, r_out, REQ_A, N_DECODE)
        _reset(w_in)
        _reset(w_in)  # idempotent
        toks = _request(w_in, r_out, REQ_B, N_DECODE)
        assert len(toks) == N_DECODE
        assert p.poll() is None
    finally:
        p.kill()
        p.wait(timeout=15)
        log.close()
