"""nanoattention LSP1 live gate (Engine Matrix row 15).

Fail-closed: needs a built ls-worker-nanoattention (LS_NANO_BIN), a
nanoattention checkout at the pinned upstream commit (NANO_SRC) and a
model directory (MODEL), plus liblsp1.so. Missing any fails, so the test
never silently passes. nanoattention is aarch64 macOS Metal only
(build.zig panics on other targets), so this runs only where a real
Metal device exists. It drives the worker over a real lsp1 mailbox
(ctypes over liblsp1.so, house pattern): feed greedy input ids into a
first-stage slice, consume the produced hidden frame, check the record
is non-empty and well-shaped. Raw-id parity vs the serial engine is a
separate live gate.
"""
import ctypes
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

LSP1_LIB = Path(__file__).resolve().parents[1] / "liblsp1.so"


def _session_dir(session: str) -> Path:
    """Mirror lsp1_session_dir exactly (lsp1.c): LSP1_SHM_DIR override,
    /tmp on macOS, /dev/shm elsewhere."""
    if sys.platform == "darwin":
        base = os.environ.get("LSP1_SHM_DIR") or "/tmp"
    else:
        base = "/dev/shm"
    return Path(base) / f"layersplice-{session}"


def _env(name):
    val = os.environ.get(name)
    if not val:
        pytest.fail(f"{name} not set; live nanoattention parity requires it")
    return val


class Lsp1:
    """Minimal ctypes shim over liblsp1.so (house pattern)."""

    def __init__(self):
        assert LSP1_LIB.exists(), f"build liblsp1.so first: {LSP1_LIB}"
        self.lib = ctypes.CDLL(str(LSP1_LIB))
        self.lib.lsp1_channel_create.restype = ctypes.c_void_p
        self.lib.lsp1_channel_create.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint64,
            ctypes.c_uint32, ctypes.c_uint32,
        ]
        self.lib.lsp1_channel_open.restype = ctypes.c_void_p
        self.lib.lsp1_channel_open.argtypes = [
            ctypes.c_char_p, ctypes.c_bool, ctypes.c_double,
        ]
        self.lib.lsp1_produce.restype = ctypes.c_uint32
        self.lib.lsp1_produce.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_bool,
        ]
        self.lib.lsp1_consume.restype = ctypes.c_int
        self.lib.lsp1_consume.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_double,
        ]

    def create(self, path, name, dtype=4):
        ch = self.lib.lsp1_channel_create(
            str(path).encode(), name.encode(), 1 << 20, dtype, 3)
        assert ch, f"cannot create {path}"
        return ch

    def open(self, path):
        ch = self.lib.lsp1_channel_open(str(path).encode(), False, 30.0)
        assert ch, f"cannot open {path}"
        return ch

    def send(self, chan, tokens):
        payload = b"".join(int(t).to_bytes(4, "little") for t in tokens)
        shape = (ctypes.c_uint32 * 3)(1, len(tokens), 1)
        rc = self.lib.lsp1_produce(chan, payload, len(payload), shape, 0, False)
        assert rc != 0xFFFFFFFF, "produce failed"

    def recv(self, chan, timeout=60.0):
        """Returns (shape3, payload bytes)."""
        buf = (ctypes.c_char * (1 << 20))()
        shape = (ctypes.c_uint32 * 3)()
        flags = ctypes.c_uint32()
        rc = self.lib.lsp1_consume(
            chan, buf, 1 << 20, shape, ctypes.byref(flags), timeout)
        assert rc == 1, f"consume rc={rc}"
        n = shape[0] * shape[1] * shape[2]
        return tuple(shape), bytes(buf[: n * 4])


def test_nano_lsp1_live():
    bin_ = Path(_env("LS_NANO_BIN"))
    src = Path(_env("NANO_SRC"))
    model = Path(_env("MODEL"))
    assert bin_.exists(), "LS_NANO_BIN missing"
    assert src.is_dir(), "NANO_SRC missing"
    assert model.is_dir(), "MODEL missing"

    cap = subprocess.run(
        [str(bin_), "--capabilities"],
        text=True, capture_output=True, check=False,
    )
    assert cap.returncode == 0, cap.stderr
    assert "engine=nanoattention" in cap.stdout, cap.stdout
    assert "cap=kv_export supported" in cap.stdout, cap.stdout
    assert "cap=draft_verify absent" in cap.stdout, cap.stdout

    # First-stage slice: tokens in, hidden [1,S,D] fp32 out.
    lsp = Lsp1()
    session = "nano-live"
    sdir = _session_dir(session)
    sdir.mkdir(parents=True, exist_ok=True)
    in_ch = lsp.create(sdir / "in.shm", "in", dtype=4)   # LSP1_DTYPE_U32
    out_ch = lsp.create(sdir / "out.shm", "out", dtype=3)  # LSP1_DTYPE_FP32
    proc = subprocess.Popen(
        [str(bin_), "--model", str(model), "--session", session,
         "--layers", "0:1", "--parts", "all", "--first",
         "--chan-in", "in", "--chan-out", "out"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        lsp.send(in_ch, [1, 2, 3])
        shape, payload = lsp.recv(out_ch, timeout=120.0)
        assert shape[0] == 1 and shape[1] == 3, f"bad shape {shape}"
        assert shape[2] > 0, f"bad hidden width {shape}"
        floats = struct.unpack(f"<{shape[1] * shape[2]}f", payload)
        assert any(v != 0.0 for v in floats), "hidden frame is all zeros"
    finally:
        proc.terminate()
        proc.wait(timeout=10)
