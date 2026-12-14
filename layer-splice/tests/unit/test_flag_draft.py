"""FLAG_DRAFT (bit5) — wire contract + non-implementing worker rejection.

DRAFT is a worker-side K-step autoregression op only ls-worker-llamacpp
implements; every other worker must fail loudly rather than silently
forward it (ABI section on flags, offset 204).
"""

import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from layersplice import mailbox as mb, lsp1py  # noqa: E402

NATIVE = os.path.join(os.path.dirname(__file__), "..", "..", "native")


def test_verify_constant_parity():
    assert mb.FLAG_VERIFY == 8
    assert lsp1py.LSP1_VERIFY == 8


def test_draft_constant_parity():
    assert mb.FLAG_DRAFT == 32
    assert lsp1py.LSP1_DRAFT == 32


def test_draft_wire_roundtrip(tmp_path):
    sess = f"draftrt{os.getpid()}"
    w = mb.ChannelWriter.create(sess, "ctl", (1, 4), "u32")
    payload = np.array([[9707, 8, 0, 0]], dtype=np.uint32)
    w.send_frame(payload.tobytes(), tuple(payload.shape), mb.FLAG_DRAFT)
    buf, shape, flags, end = mb.ChannelReader.open(
        sess, "ctl", timeout_s=30).recv_frame(int(30e9))
    assert flags & mb.FLAG_DRAFT
    assert not end
    arr = np.frombuffer(buf, dtype=np.uint32)
    assert arr[0] == 9707 and arr[1] == 8


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs cc")
def test_generic_worker_rejects_draft():
    """ls_worker_generic (any backend) must die loudly on FLAG_DRAFT."""
    with tempfile.TemporaryDirectory() as tmp:
        binp = os.path.join(tmp, "ls_wg")
        subprocess.check_call(
            ["cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-o", binp,
             os.path.join(NATIVE, "ls_worker_generic.c"),
             os.path.join(NATIVE, "ls_engine_stub.c"),
             os.path.join(NATIVE, "lsp1.c"), "-lpthread"])
        sess = f"draftrej{os.getpid()}"
        w_in = mb.ChannelWriter.create(sess, "cin", (1, 64), "u32")
        mb.ChannelWriter.create(sess, "cout", (1, 64, 128), "fp32")
        p = subprocess.Popen(
            [binp, "--model", "stub", "--layers", "0:2",
             "--first", "--session", sess,
             "--chan-in", "cin", "--chan-out", "cout"],
            stderr=subprocess.PIPE, text=True)
        try:
            draft = np.array([[9707, 8]], dtype=np.uint32)
            w_in.send_frame(draft.tobytes(), tuple(draft.shape),
                            mb.FLAG_DRAFT)
            _, err = p.communicate(timeout=30)
            assert p.returncode != 0
            assert "DRAFT" in err
        finally:
            if p.poll() is None:
                p.kill()
