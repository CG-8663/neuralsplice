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
import time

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


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs cc")
def test_generic_worker_rejects_short_kv_import():
    """A short --chan-kv-in stream dies before install and before ready."""
    with tempfile.TemporaryDirectory() as tmp:
        binp = os.path.join(tmp, "ls_wg")
        subprocess.check_call(
            ["cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-o", binp,
             os.path.join(NATIVE, "ls_worker_generic.c"),
             os.path.join(NATIVE, "ls_engine_stub.c"),
             os.path.join(NATIVE, "lsp1.c"), "-lpthread"])
        sess = f"kvshort{os.getpid()}"
        mb.ChannelWriter.create(sess, "cin", (1, 8), "u32")
        mb.ChannelWriter.create(sess, "cout", (1, 8), "u32")
        kv = mb.ChannelWriter.create(sess, "kvin", (1, 4, 4), "bf16")
        ready = os.path.join(tmp, "ready")
        p = subprocess.Popen(
            [binp, "--model", "stub", "--layers", "0:2",
             "--first", "--last", "--session", sess,
             "--chan-in", "cin", "--chan-out", "cout",
             "--chan-kv-in", "kvin", "--ready-file", ready],
            stderr=subprocess.PIPE, text=True)
        try:
            kv.send_frame(b"\x00\x00", (1, 1, 1), mb.FLAG_END_OF_SESSION)
            _, err = p.communicate(timeout=30)
            assert p.returncode != 0
            assert "kv import short stream" in err
            assert not os.path.exists(ready)
        finally:
            if p.poll() is None:
                p.kill()


def _compile(tmp):
    binp = os.path.join(tmp, "ls_wg")
    subprocess.check_call(
        ["cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-o", binp,
         os.path.join(NATIVE, "ls_worker_generic.c"),
         os.path.join(NATIVE, "ls_engine_stub.c"),
         os.path.join(NATIVE, "lsp1.c"), "-lpthread"])
    return binp


def _wait_ready(p, ready):
    for _ in range(80):
        if os.path.exists(ready):
            return
        if p.poll() is not None:
            raise AssertionError(p.stderr.read())
        time.sleep(0.05)
    raise AssertionError("worker did not become ready")


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs cc")
def test_import_then_reset_before_forward():
    with tempfile.TemporaryDirectory() as tmp:
        sess = f"kvreset{os.getpid()}"
        cin = mb.ChannelWriter.create(sess, "cin", (1, 8), "u32")
        mb.ChannelWriter.create(sess, "cout", (1, 8), "u32")
        kv = mb.ChannelWriter.create(sess, "kvin", (1, 2, 2), "bf16")
        ready = os.path.join(tmp, "ready")
        p = subprocess.Popen(
            [_compile(tmp), "--model", "trace", "--layers", "0:2",
             "--first", "--last", "--n-ctx", "32", "--session", sess,
             "--chan-in", "cin", "--chan-out", "cout",
             "--chan-kv-in", "kvin", "--ready-file", ready],
            stderr=subprocess.PIPE, text=True)
        try:
            frame = b"\x00" * 8
            for _ in range(4):
                kv.send_frame(frame, (1, 2, 2), 0)
            kv.send_frame(b"\x00\x00", (1, 1, 1), mb.FLAG_END_OF_SESSION)
            _wait_ready(p, ready)
            cin.send_frame(np.array([[0xFFFFFFFF]], dtype=np.uint32).tobytes(),
                           (1, 1), mb.FLAG_RESET)
            cin.send_frame(np.array([[7]], dtype=np.uint32).tobytes(), (1, 1), 0)
            out = mb.ChannelReader.open(sess, "cout", timeout_s=30)
            buf, _, _, _ = out.recv_frame(int(30e9))
            assert int(np.frombuffer(buf, dtype=np.uint32)[0]) == (36 + 7) % 128
            assert p.poll() is None
        finally:
            if p.poll() is None:
                p.kill()


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs cc")
def test_import_reset_then_draft_trim_keeps_rows():
    with tempfile.TemporaryDirectory() as tmp:
        sess = f"kvstale{os.getpid()}"
        cin = mb.ChannelWriter.create(sess, "cin", (1, 8), "u32")
        mb.ChannelWriter.create(sess, "cout", (1, 8), "u32")
        kv = mb.ChannelWriter.create(sess, "kvin", (1, 2, 2), "bf16")
        ready = os.path.join(tmp, "ready")
        p = subprocess.Popen(
            [_compile(tmp), "--model", "trace", "--layers", "0:2",
             "--first", "--last", "--n-ctx", "32", "--session", sess,
             "--chan-in", "cin", "--chan-out", "cout",
             "--chan-kv-in", "kvin", "--ready-file", ready],
            stderr=subprocess.PIPE, text=True)
        try:
            frame = b"\x00" * 8
            for _ in range(4):
                kv.send_frame(frame, (1, 2, 2), 0)
            kv.send_frame(b"\x00\x00", (1, 1, 1), mb.FLAG_END_OF_SESSION)
            _wait_ready(p, ready)
            cin.send_frame(np.array([[0xFFFFFFFF]], dtype=np.uint32).tobytes(),
                           (1, 1), mb.FLAG_RESET)
            cin.send_frame(np.array([[7, 3]], dtype=np.uint32).tobytes(),
                           (1, 2), mb.FLAG_DRAFT)
            out = mb.ChannelReader.open(sess, "cout", timeout_s=30)
            got = np.frombuffer(out.recv_frame(int(30e9))[0], dtype=np.uint32)
            assert list(got) == [100, 101, 102]
            cin.send_frame(np.array([[1]], dtype=np.uint32).tobytes(),
                           (1, 1), mb.FLAG_COMMIT)
            cin.send_frame(np.array([[9]], dtype=np.uint32).tobytes(), (1, 1), 0)
            tok = int(np.frombuffer(out.recv_frame(int(30e9))[0], dtype=np.uint32)[0])
            assert tok == (36 + 7 + 100 + 9) % 128
            assert p.poll() is None
        finally:
            if p.poll() is None:
                p.kill()


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs cc")
def test_export_kv_without_channel_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        sess = f"kvmiss{os.getpid()}"
        cin = mb.ChannelWriter.create(sess, "cin", (1, 8), "u32")
        mb.ChannelWriter.create(sess, "cout", (1, 8), "u32")
        ready = os.path.join(tmp, "ready")
        p = subprocess.Popen(
            [_compile(tmp), "--model", "trace", "--layers", "0:2",
             "--first", "--last", "--session", sess,
             "--chan-in", "cin", "--chan-out", "cout", "--ready-file", ready],
            stderr=subprocess.PIPE, text=True)
        try:
            _wait_ready(p, ready)
            cin.send_frame(np.array([[7]], dtype=np.uint32).tobytes(),
                           (1, 1), mb.FLAG_EXPORT_KV)
            _, err = p.communicate(timeout=30)
            assert p.returncode != 0
            assert "kv export channel absent" in err
        finally:
            if p.poll() is None:
                p.kill()


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs cc")
def test_companion_frame_is_refused_before_use():
    with tempfile.TemporaryDirectory() as tmp:
        sess = f"companion{os.getpid()}"
        cin = mb.ChannelWriter.create(sess, "cin", (1, 8), "u32")
        mb.ChannelWriter.create(sess, "cout", (1, 8), "u32")
        ready = os.path.join(tmp, "ready")
        p = subprocess.Popen(
            [_compile(tmp), "--model", "trace", "--layers", "0:2",
             "--first", "--last", "--session", sess,
             "--chan-in", "cin", "--chan-out", "cout", "--ready-file", ready],
            stderr=subprocess.PIPE, text=True)
        try:
            _wait_ready(p, ready)
            cin.send_frame(np.array([[7]], dtype=np.uint32).tobytes(),
                           (1, 1), 64)  # LSP1_NEXT_COMPANION, no python alias yet
            _, err = p.communicate(timeout=30)
            assert p.returncode != 0
            assert "LSP1_NEXT_COMPANION unsupported" in err
        finally:
            if p.poll() is None:
                p.kill()


def test_trim_reimports_retained_baseline():
    with tempfile.TemporaryDirectory() as tmp:
        sess = f"kvreimp{os.getpid()}"
        cin = mb.ChannelWriter.create(sess, "cin", (1, 8), "u32")
        mb.ChannelWriter.create(sess, "cout", (1, 8), "u32")
        kv = mb.ChannelWriter.create(sess, "kvin", (1, 2, 2), "bf16")
        ready = os.path.join(tmp, "ready")
        p = subprocess.Popen(
            [_compile(tmp), "--model", "trace", "--layers", "0:2",
             "--first", "--last", "--n-ctx", "32", "--session", sess,
             "--chan-in", "cin", "--chan-out", "cout",
             "--chan-kv-in", "kvin", "--ready-file", ready],
            stderr=subprocess.PIPE, text=True)
        try:
            frame = b"\x00" * 8
            for _ in range(4):
                kv.send_frame(frame, (1, 2, 2), 0)
            kv.send_frame(b"\x00\x00", (1, 1, 1), mb.FLAG_END_OF_SESSION)
            _wait_ready(p, ready)
            cin.send_frame(np.array([[9]], dtype=np.uint32).tobytes(), (1, 1), 0)
            cin.send_frame(np.array([[11]], dtype=np.uint32).tobytes(), (1, 1), 0)
            out = mb.ChannelReader.open(sess, "cout", timeout_s=30)
            out.recv_frame(int(30e9))
            out.recv_frame(int(30e9))
            cin.send_frame(np.array([[1]], dtype=np.uint32).tobytes(),
                           (1, 1), mb.FLAG_COMMIT)
            cin.send_frame(np.array([[13]], dtype=np.uint32).tobytes(), (1, 1), 0)
            tok = int(np.frombuffer(out.recv_frame(int(30e9))[0], dtype=np.uint32)[0])
            # reopen checksum 36, re-import sets 1, replay retains 9, then 13.
            assert tok == (1 + 9 + 13) % 128
            assert p.poll() is None
        finally:
            if p.poll() is None:
                p.kill()


def test_draft_first_partial_trim_then_token():
    with tempfile.TemporaryDirectory() as tmp:
        sess = f"drafttrim{os.getpid()}"
        cin = mb.ChannelWriter.create(sess, "cin", (1, 8), "u32")
        mb.ChannelWriter.create(sess, "cout", (1, 8), "u32")
        ready = os.path.join(tmp, "ready")
        p = subprocess.Popen(
            [_compile(tmp), "--model", "trace", "--layers", "0:2",
             "--first", "--last", "--n-ctx", "32", "--session", sess,
             "--chan-in", "cin", "--chan-out", "cout", "--ready-file", ready],
            stderr=subprocess.PIPE, text=True)
        try:
            _wait_ready(p, ready)
            cin.send_frame(np.array([[7, 3]], dtype=np.uint32).tobytes(),
                           (1, 2), mb.FLAG_DRAFT)
            out = mb.ChannelReader.open(sess, "cout", timeout_s=30)
            buf, shape, _, _ = out.recv_frame(int(30e9))
            got = np.frombuffer(buf, dtype=np.uint32)
            assert list(got) == [100, 101, 102]
            cin.send_frame(np.array([[1]], dtype=np.uint32).tobytes(),
                           (1, 1), mb.FLAG_COMMIT)
            cin.send_frame(np.array([[9]], dtype=np.uint32).tobytes(), (1, 1), 0)
            buf, _, _, _ = out.recv_frame(int(30e9))
            # checksum starts at 36; retained rows are 7 and 100, then 9.
            assert int(np.frombuffer(buf, dtype=np.uint32)[0]) == (36 + 7 + 100 + 9) % 128
            assert p.poll() is None
        finally:
            if p.poll() is None:
                p.kill()
