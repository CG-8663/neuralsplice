#!/usr/bin/env python3
"""Generic-worker protocol conformance over the stub backend.

Builds ls_worker_generic.c + ls_engine_stub.c + lsp1.c and drives real LSP1
SHM channels on any host (no GPU, no model). Covers the two protocol paths
the engine backends depend on:

  non-hop  first-stage tokens -> hidden mid -> last-stage argmax + EOS
  hop      per-layer records; non-final hops emit hidden, final hop emits
           argmax (+ EOS), SEND_LOGITS yields a trailing logits record

Run: python3 test_generic_stub.py   (needs cc on PATH)
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from layersplice import mailbox as mb  # noqa: E402

NATIVE = os.path.dirname(os.path.abspath(__file__))


def build(tmp):
    binp = os.path.join(tmp, "ls_wg")
    subprocess.check_call(
        ["cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-o", binp,
         os.path.join(NATIVE, "ls_worker_generic.c"),
         os.path.join(NATIVE, "ls_engine_stub.c"),
         os.path.join(NATIVE, "lsp1.c"), "-lpthread"])
    return binp


def test_pipeline(binp, sess):
    w_in = mb.ChannelWriter.create(sess, "s1in", (1, 128), "u32")
    w_mid = mb.ChannelWriter.create(sess, "mid", (1, 128, 64), "fp32")
    w_out = mb.ChannelWriter.create(sess, "s2out", (1, 128, 128), "fp32")
    p1 = subprocess.Popen([binp, "--model", "stub", "--layers", "0:2",
                           "--first", "--session", sess, "--n-ctx", "4",
                           "--chan-in", "s1in", "--chan-out", "mid"])
    p2 = subprocess.Popen([binp, "--model", "stub", "--layers", "2:4",
                           "--last", "--session", sess, "--n-ctx", "4",
                           "--chan-in", "mid", "--chan-out", "s2out"])
    try:
        r = mb.ChannelReader.open(sess, "s2out", timeout_s=30)
        ids = np.array([[5, 6, 7]], dtype=np.uint32)
        w_in.send_frame(ids.tobytes(), ids.shape, mb.FLAG_VERIFY)
        buf, shape, _, _ = r.recv_frame(int(5e9))
        assert shape == (1, 3, 1)
        # Both stages must reclaim two rows or the next record exceeds context.
        w_in.send_frame((2).to_bytes(4, "little"), (1, 1), mb.FLAG_COMMIT)
        w_in.send_frame(ids.tobytes(), ids.shape, mb.FLAG_END_OF_SESSION)
        buf, shape, _flags, end = r.recv_frame(int(30e9))
        tok = np.frombuffer(buf, dtype=np.uint32)
        assert tok[0] == 42 and shape == (1, 1, 1) and end
    finally:
        for p in (p1, p2):
            p.wait(10)
        assert p1.returncode == 0 and p2.returncode == 0


def test_verify(binp, sess, model="stub"):
    w = mb.ChannelWriter.create(sess, "ids", (1, 8), "u32")
    mb.ChannelWriter.create(sess, "tokens", (1, 128), "u32").close()
    r = mb.ChannelReader.open(sess, "tokens", timeout_s=5)
    cmd = [binp, "--model", model, "--layers", "0:2", "--first", "--last",
           "--session", sess, "--chan-in", "ids", "--chan-out", "tokens", "--n-ctx", "7"]

    def send(ids, flags=0):
        w.send_frame(np.array(ids, np.uint32).tobytes(), (1, len(ids)), flags, int(5e9))

    def expect(values, dtype=np.uint32, eog=0):
        buf, shape, flags, _ = r.recv_frame(int(5e9))
        assert flags >> 16 == eog, (flags, eog)
        assert shape == (1, len(values), 1)
        np.testing.assert_array_equal(np.frombuffer(buf, dtype, len(values)), values)

    with subprocess.Popen(cmd) as p:
        try:
            send([7, 8])
            expect([51], eog=1)
            send([1, 5, 9, 2], mb.FLAG_VERIFY | mb.FLAG_SEND_LOGITS | mb.FLAG_VERIFY_STABLE)
            expect([52, 57, 66, 68], eog=2)  # both 57 and 66 are EOG
            expect([53, 58, 67, 69], np.float16)
            if model == "interleave":
                send([3])
                expect([71])
                send([3], mb.FLAG_COMMIT)
            else:
                send([2], mb.FLAG_COMMIT)
            send([3, 4], mb.FLAG_VERIFY)
            expect([60, 64])  # retained [7,8,1,5], not [7,8,1,5,9,2]
            send([1], mb.FLAG_COMMIT)
            send([2])
            expect([62])  # the second snapshot must replace the first
            send([0], mb.FLAG_COMMIT | mb.FLAG_END_OF_SESSION)
            assert p.wait(timeout=5) == 0
        finally:
            if p.poll() is None:
                p.kill()
            w.close()
            r.close()
            mb.destroy(sess)


def test_hop_logits(binp, sess):
    # hop + chan-out2: argmax and its SEND_LOGITS tail must arrive as a pair
    # on out2 — never split across out/out2. The logits
    # record is fp16 on the wire (finding 1).
    w_in = mb.ChannelWriter.create(sess, "hin", (1, 64, 64), "fp32")
    w_out = mb.ChannelWriter.create(sess, "hout", (1, 64, 128), "fp32")
    w_out2 = mb.ChannelWriter.create(sess, "hout2", (1, 64, 128), "fp32")
    p = subprocess.Popen([binp, "--model", "stub", "--layers", "0:2",
                          "--last", "--hop", "--parts", "mlp",
                          "--session", sess, "--chan-out2", "hout2",
                          "--chan-in", "hin", "--chan-out", "hout"])
    try:
        r = mb.ChannelReader.open(sess, "hout", timeout_s=30)
        r2 = mb.ChannelReader.open(sess, "hout2", timeout_s=30)
        h = np.random.randn(1, 8, 64).astype(np.float32)
        for i in range(2):  # n_owned=2 -> one record per layer
            w_in.send_frame(h.tobytes(), h.shape,
                            mb.FLAG_SEND_LOGITS |
                            (mb.FLAG_END_OF_SESSION if i == 1 else 0))
        b1, s1, _f1, _e1 = r.recv_frame(int(30e9))  # layer 0: hidden on out
        b2, s2, _f2, e2 = r2.recv_frame(int(30e9))  # final: argmax on out2
        b3, s3, _f3, _e3 = r2.recv_frame(int(30e9))  # logits pair on out2
        assert np.allclose(np.frombuffer(b1, dtype=np.float32), h.ravel())
        assert s1 == (1, 8, 64)
        tok = np.frombuffer(b2, dtype=np.uint32)
        assert tok[0] == 42 and s2 == (1, 1, 1) and e2
        # composer convention: fp16 logits = first prod(shape)*2 bytes of
        # the record buffer (channel dtype derives the buffer length)
        nbytes16 = int(np.prod(s3)) * 2
        lg = np.frombuffer(b3[:nbytes16], dtype=np.float16)
        assert s3 == (1, 1, 128) and len(lg) == 128
        assert float(lg[42]) == 1.0
    finally:
        p.wait(10)
        assert p.returncode == 0


def test_norm_tail_open(binp, sess):
    # parts=norm may own an empty layer range (lo==hi): a pure norm+head
    # tail stage. The stub must accept it; other parts must refuse.
    w_in = mb.ChannelWriter.create(sess, "nin", (1, 64, 64), "fp32")
    w_out = mb.ChannelWriter.create(sess, "nout", (1, 64, 128), "fp32")
    p = subprocess.Popen([binp, "--model", "stub", "--layers", "4:4",
                          "--parts", "norm",
                          "--session", sess,
                          "--chan-in", "nin", "--chan-out", "nout"])
    try:
        r = mb.ChannelReader.open(sess, "nout", timeout_s=30)
        h = np.zeros((1, 4, 64), dtype=np.float32)
        w_in.send_frame(h.tobytes(), h.shape, mb.FLAG_END_OF_SESSION)
        buf, shape, _f, end = r.recv_frame(int(30e9))
        assert np.frombuffer(buf, dtype=np.uint32)[0] == 42 and end
    finally:
        p.wait(10)
        assert p.returncode == 0
    # empty range + non-norm part must fail at open
    bad = subprocess.run([binp, "--model", "stub", "--layers", "4:4",
                          "--parts", "mlp", "--session", sess + "x",
                          "--chan-in", "nin", "--chan-out", "nout"],
                         capture_output=True, text=True, timeout=15)
    assert bad.returncode != 0
    assert "norm-tail" in bad.stderr


def test_undersized_hidden_channel(binp, sess):
    tokens = mb.ChannelWriter.create(sess, "in", (1, 32), "u32")
    mid = mb.ChannelWriter.create(sess, "mid", (1, 1, 64), "fp32")
    cmd = [binp, "--model", "stub", "--layers", "0:2", "--first",
           "--session", sess, "--n-ctx", "32", "--chan-in", "in", "--chan-out", "mid"]
    tokens.send_frame(bytes(32 * 4), (1, 32), mb.FLAG_END_OF_SESSION)
    result = subprocess.run(cmd, stderr=subprocess.PIPE, timeout=10)
    assert result.returncode != 0 and b"hidden output" in result.stderr


def test_oversize_record_rejected(binp, sess):
    # wire-controlled S must not exceed --n-ctx: the
    # worker dies on a malformed record instead of writing past h_out.
    w_in = mb.ChannelWriter.create(sess, "oin", (1, 64, 64), "fp32")
    w_out = mb.ChannelWriter.create(sess, "oout", (1, 64, 128), "fp32")
    p = subprocess.Popen([binp, "--model", "stub", "--layers", "0:2",
                          "--n-ctx", "4",
                          "--session", sess,
                          "--chan-in", "oin", "--chan-out", "oout"],
                         stderr=subprocess.PIPE)
    h = np.zeros((1, 8, 64), dtype=np.float32)  # S=8 > n_ctx=4
    w_in.send_frame(h.tobytes(), h.shape, 0)
    rc = p.wait(15)
    err = p.stderr.read().decode()
    assert rc != 0 and "n-ctx" in err


def test_wrong_embd_record_rejected(binp, sess):
    # a hidden record declaring shape[2]!=n_embd (e.g. [1,4000,1]
    # under a big n_ctx) passed S<=n_ctx then OOB-read buf. The worker
    # must reject it before ls_engine_forward.
    w_in = mb.ChannelWriter.create(sess, "win", (1, 64, 64), "fp32")
    w_out = mb.ChannelWriter.create(sess, "wout", (1, 64, 128), "fp32")
    p = subprocess.Popen([binp, "--model", "stub", "--layers", "0:2",
                          "--session", sess,
                          "--chan-in", "win", "--chan-out", "wout"],
                         stderr=subprocess.PIPE)
    bad = np.zeros((1, 4000, 1), dtype=np.float32)  # S=4000<=n_ctx, D=1
    w_in.send_frame(bad.tobytes(), bad.shape, 0)
    rc = p.wait(15)
    err = p.stderr.read().decode()
    assert rc != 0 and "n_embd" in err


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        binp = build(tmp)
        sess = "tgen" + str(os.getpid())
        test_verify(binp, sess + "v")
        test_verify(binp, sess + "r", "snapshot")
        test_verify(binp, sess + "i", "interleave")
        test_pipeline(binp, sess + "a")
        test_hop_logits(binp, sess + "b")
        test_norm_tail_open(binp, sess + "c")
        test_oversize_record_rejected(binp, sess + "d")
        test_undersized_hidden_channel(binp, sess + "f")
        test_wrong_embd_record_rejected(binp, sess + "e")
        print("generic-worker stub conformance OK")
