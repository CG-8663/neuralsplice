"""FLAG_COMMIT (bit4): wire contract, resident resets and trim validation."""

import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from layersplice import mailbox as mb, lsp1py  # noqa: E402

NATIVE = os.path.join(os.path.dirname(__file__), "..", "..", "native")


def test_commit_constant_parity():
    assert mb.FLAG_COMMIT == 16
    assert lsp1py.LSP1_COMMIT == 16


def test_commit_wire_roundtrip(tmp_path):
    sess = f"commitrt{os.getpid()}"
    w = mb.ChannelWriter.create(sess, "ctl", (1, 4), "u32")
    payload = np.array([[7, 0, 0, 0]], dtype=np.uint32)
    w.send_frame(payload.tobytes(), tuple(payload.shape), mb.FLAG_COMMIT)
    buf, shape, flags, end = mb.ChannelReader.open(
        sess, "ctl", timeout_s=30).recv_frame(int(30e9))
    assert flags & mb.FLAG_COMMIT
    assert not end
    assert np.frombuffer(buf, dtype=np.uint32)[0] == 7


def _build_generic(tmp):
    binp = os.path.join(tmp, "ls_wg")
    subprocess.check_call(
        ["cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-o", binp,
         os.path.join(NATIVE, "ls_worker_generic.c"),
         os.path.join(NATIVE, "ls_engine_stub.c"),
         os.path.join(NATIVE, "lsp1.c"), "-lpthread"])
    return binp


def _spawn_generic(binp, sess):
    w_in = mb.ChannelWriter.create(sess, "cin", (1, 64), "u32")
    mb.ChannelWriter.create(sess, "cout", (1, 64, 128), "fp32")
    p = subprocess.Popen(
        [binp, "--model", "stub", "--layers", "0:2",
         "--first", "--session", sess,
         "--chan-in", "cin", "--chan-out", "cout"],
        stderr=subprocess.PIPE, text=True)
    return p, w_in


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs cc")
def test_generic_worker_commit_trim_underflow():
    """ls_worker_generic tracks virtual pos; COMMIT n_trim > pos dies."""
    with tempfile.TemporaryDirectory() as tmp:
        binp = _build_generic(tmp)
        sess = f"commitrej{os.getpid()}"
        p, w_in = _spawn_generic(binp, sess)
        try:
            trim = np.array([[4]], dtype=np.uint32)
            w_in.send_frame(trim.tobytes(), tuple(trim.shape),
                            mb.FLAG_COMMIT)
            _, err = p.communicate(timeout=30)
            assert p.returncode != 0
            assert "commit trim underflow" in err
        finally:
            if p.poll() is None:
                p.kill()


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs cc")
def test_generic_worker_commit_reset():
    """COMMIT 0xFFFFFFFF re-bases virtual pos to 0 (ABI reset sentinel)."""
    with tempfile.TemporaryDirectory() as tmp:
        binp = _build_generic(tmp)
        sess = f"commitrst{os.getpid()}"
        p, w_in = _spawn_generic(binp, sess)
        try:
            ids = np.array([[1, 2, 3]], dtype=np.uint32)
            w_in.send_frame(ids.tobytes(), tuple(ids.shape), 0)
            reset = np.array([[0xFFFFFFFF]], dtype=np.uint32)
            w_in.send_frame(reset.tobytes(), tuple(reset.shape),
                            mb.FLAG_COMMIT)
            time.sleep(0.5)
            assert p.poll() is None  # sentinel must not kill the worker
            trim = np.array([[1]], dtype=np.uint32)
            w_in.send_frame(trim.tobytes(), tuple(trim.shape),
                            mb.FLAG_COMMIT)
            _, err = p.communicate(timeout=30)
            assert p.returncode != 0
            assert "commit trim underflow" in err
        finally:
            if p.poll() is None:
                p.kill()


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs cc")
def test_generic_repeated_resets_restore_engine_context(tmp_path):
    """Three full-context requests, one PID. Counter-only resets exhaust the backend."""
    sess = f"commitmulti{os.getpid()}"
    writer = mb.ChannelWriter.create(sess, "in", (1, 3), "u32")
    mb.ChannelWriter.create(sess, "out", (1, 1), "u32").close()
    reader = mb.ChannelReader.open(sess, "out", timeout_s=5)
    cmd = [_build_generic(tmp_path), "--model", "stub", "--layers", "0:2",
           "--first", "--last", "--n-ctx", "3", "--session", sess,
           "--chan-in", "in", "--chan-out", "out"]
    with subprocess.Popen(cmd) as p:
        try:
            for i, flags in enumerate((mb.FLAG_RESET, 0, mb.FLAG_RESET)):
                writer.send_frame(b"\xff" * 4, (1, 1), mb.FLAG_COMMIT | flags, int(5e9))
                writer.send_frame(np.array([1, 2, 3], np.uint32).tobytes(), (1, 3),
                                  mb.FLAG_END_OF_SESSION if i == 2 else 0, int(5e9))
                buf, _, _, end = reader.recv_frame(int(5e9))
                assert int.from_bytes(buf, "little") == 42 and end == (i == 2)
            assert p.wait(timeout=5) == 0
        finally:
            if p.poll() is None:
                p.kill()
            writer.close()
            reader.close()
            mb.destroy(sess)


@pytest.mark.parametrize("worker", ["worker_mlx", "worker_phosphene"])
def test_resident_mlx_control_records(worker, tmp_path):
    """Use a small local MLX checkpoint, not a mocked tensor backend."""
    model = os.environ.get("LS_TEST_MLX_MODEL")
    if not model:
        pytest.skip("needs LS_TEST_MLX_MODEL and mlx_lm")
    import mlx.core as mx
    import mlx_lm

    target, _ = mlx_lm.load(model)
    ids = [1, 2, 3]
    expected = []
    for _ in range(3):
        expected.append(int(mx.argmax(target(mx.array([ids + expected]))[0, -1]).item()))
    sid = f"mlxctl-{os.getpid()}-{worker}"
    inp = mb.ChannelWriter.create(sid, "in", (1, 16), "u32")
    out = mb.ChannelWriter.create(sid, "out", (1, 16), "u32")
    reader = mb.ChannelReader.open(sid, "out", timeout_s=5)

    def send(tokens, flags=0):
        inp.send_frame(np.array(tokens, dtype=np.uint32).tobytes(), (1, len(tokens)), flags, int(15e9))

    def receive():
        buf, _, _, _ = reader.recv_frame(int(15e9))
        return np.frombuffer(buf, dtype=np.uint32).tolist()

    cmd = [sys.executable, "-m", f"layersplice.{worker}", "--model", model,
           "--layers", f"0:{len(target.model.layers)}", "--first", "--last",
           "--session", sid, "--chan-in", "in", "--chan-out", "out"]
    proc = subprocess.Popen(cmd)
    try:
        send(ids)
        assert receive() == expected[:1]
        send([1], mb.FLAG_COMMIT)
        send(ids[-1:])
        assert receive() == expected[:1]
        send([0xFFFFFFFF], mb.FLAG_COMMIT | mb.FLAG_RESET)
        send(ids)
        assert receive() == expected[:1]
        if worker == "worker_mlx":
            send([expected[0], 2], mb.FLAG_DRAFT)
            assert receive() == expected[1:]
        send([0], mb.FLAG_COMMIT | mb.FLAG_END_OF_SESSION)
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        reader.close()
        out.close()
        inp.close()
        mb.destroy(sid)


def test_worker_mlx_commit_trim():
    """worker_mlx applies FLAG_COMMIT as a KV rollback on every cache."""
    worker_mlx = pytest.importorskip("layersplice.worker_mlx")

    class FakeCache:
        def __init__(self):
            self.trims = []

        def is_trimmable(self):
            return True

        def trim(self, n):
            self.trims.append(n)

    caches = [FakeCache(), FakeCache()]
    rec = np.array([[3]], dtype=np.uint32)
    worker_mlx._commit_trim(rec, caches)
    assert [c.trims for c in caches] == [[3], [3]]


def test_worker_mlx_frame_array_passes_commit():
    """_frame_array must surface COMMIT-flagged records, not raise."""
    worker_mlx = pytest.importorskip("layersplice.worker_mlx")

    sess = f"commitmlx{os.getpid()}"
    w = mb.ChannelWriter.create(sess, "cin", (1, 4), "u32")
    r = mb.ChannelReader.open(sess, "cin", timeout_s=30)
    payload = np.array([[5, 0, 0, 0]], dtype=np.uint32)
    w.send_frame(payload.tobytes(), tuple(payload.shape), mb.FLAG_COMMIT)
    arr, flags, _end = worker_mlx._frame_array(r, r.info.dtype, 30.0)
    assert flags & worker_mlx.COMMIT
    assert int(arr.reshape(-1)[0]) == 5
    mb.destroy(sess)
