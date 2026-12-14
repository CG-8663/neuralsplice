"""Plan 9/10 `bare` gates: BARE Qwen4 CUDA engine behind the LSP1 mailbox.

Always-on (every host): the wire contract between the Rust worker and
this file, and the ABI selftest through the real liblsp1 archive.

Live gate (GB10 host, fresh lease, real weights): the mailbox path must
reproduce the untouched public serial driver token for token -- greedy
parity, 7/8-row native verify, 9-row snapshot+serial replay, adapter
mismatch refusal, and discarded-pending isolation.
"""

import ctypes
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

HC_ROOT = Path(__file__).resolve().parents[2]
WORKER = HC_ROOT / "layer-splice" / "native" / "bare-worker"
LSP1_DIR = HC_ROOT / "layer-splice" / "native"
LSP1_LIB = LSP1_DIR / "liblsp1.so"

MAGIC = 0x4558_564B
FORMAT = 1

BARE_SRC = os.environ.get("BARE_SRC")
MODEL = os.environ.get("MODEL")
DFLASH = os.environ.get("DFLASH")

LIVE = bool(BARE_SRC and MODEL and DFLASH)

CARGO = shutil.which("cargo")


def _run_abi(mode_args: list[str], timeout: int = 180) -> subprocess.CompletedProcess:
    """Run the ABI selftest binary (x86-clean; no CUDA, no bare-model)."""
    assert CARGO, "cargo is required for every gate in this file"
    return subprocess.run(
        [CARGO, "run", "--bin", "bare-worker-abi", "--", *mode_args],
        cwd=WORKER,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _run_live(mode_args: list[str], timeout: int = 1800) -> subprocess.CompletedProcess:
    """Run the live worker binary. The live feature needs the pinned
    bare-model path dep, so the manifest must already be configure.sh's
    live render."""
    assert MODEL and DFLASH, "live run needs MODEL and DFLASH"
    manifest = (WORKER / "Cargo.toml").read_text()
    assert "bare-model" in manifest, (
        "the live gate needs the live manifest: BARE_SRC=... "
        "bare-worker/configure.sh first"
    )
    assert CARGO, "cargo is required for the live gate"
    return subprocess.run(
        [
            CARGO,
            "run",
            "--release",
            "--features",
            "live",
            "--bin",
            "bare-worker",
            "--",
            *mode_args,
        ],
        cwd=WORKER,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


class Lsp1:
    """Minimal ctypes shim over liblsp1.so for the live tests."""

    U32 = 4
    END_OF_SESSION = 1
    EXPORT_KV = 4
    VERIFY = 8
    COMMIT = 16
    DRAFT = 32
    RESET = 128
    EOG_SHIFT = 16

    def __init__(self) -> None:
        assert LSP1_LIB.exists(), f"build liblsp1.so first: make -C {LSP1_DIR}"
        self.lib = ctypes.CDLL(str(LSP1_LIB))
        self.lib.lsp1_channel_create.restype = ctypes.c_void_p
        self.lib.lsp1_channel_create.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        self.lib.lsp1_channel_open.restype = ctypes.c_void_p
        self.lib.lsp1_channel_open.argtypes = [
            ctypes.c_char_p,
            ctypes.c_bool,
            ctypes.c_double,
        ]
        self.lib.lsp1_produce.restype = ctypes.c_uint32
        self.lib.lsp1_produce.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.c_bool,
        ]
        self.lib.lsp1_consume.restype = ctypes.c_int
        self.lib.lsp1_consume.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_double,
        ]

    def writer(self, path: Path, name: str):
        ch = self.lib.lsp1_channel_create(
            str(path).encode(), name.encode(), 1 << 20, self.U32, 1
        )
        assert ch, f"cannot create {path}"
        return ch

    def reader(self, path: Path):
        ch = self.lib.lsp1_channel_open(str(path).encode(), False, 30.0)
        assert ch, f"cannot open {path}"
        return ch

    def send(self, chan, tokens, flags=0):
        payload = b"".join(int(t).to_bytes(4, "little") for t in tokens)
        shape = (ctypes.c_uint32 * 3)(1, len(tokens), 1)
        rc = self.lib.lsp1_produce(chan, payload, len(payload), shape, flags, False)
        assert rc != 0xFFFFFFFF, "produce failed"

    def recv(self, chan, timeout_s=600.0):
        """Returns (u32 rows, flags) of the next record."""
        buf = (ctypes.c_char * (1 << 20))()
        shape = (ctypes.c_uint32 * 3)()
        flags = ctypes.c_uint32()
        rc = self.lib.lsp1_consume(
            chan, buf, 1 << 20, shape, ctypes.byref(flags), timeout_s
        )
        assert rc == 1, f"consume rc={rc}"
        n = shape[1]
        rows = [
            int.from_bytes(bytes(buf[i * 4 : i * 4 + 4]), "little") for i in range(n)
        ]
        return rows, flags.value

    @staticmethod
    def eog_slot(flags: int) -> int:
        return (flags >> Lsp1.EOG_SHIFT) & 0x7FFF


# --------------------------------------------------------------------------
# always-on: the wire contract between the Rust worker and this file.
# --------------------------------------------------------------------------


def _parse_wire(b: bytes) -> dict[str, Any]:
    """Mirrors wire.rs encode() field for field; refuses trailing bytes."""
    at = 0

    def u32() -> int:
        nonlocal at
        v = int.from_bytes(b[at : at + 4], "little")
        at += 4
        return v

    def u64() -> int:
        nonlocal at
        v = int.from_bytes(b[at : at + 8], "little")
        at += 8
        return v

    def take(n: int) -> bytes:
        nonlocal at
        chunk = b[at : at + n]
        at += n
        return chunk

    assert u32() == MAGIC, "magic"
    assert u32() == FORMAT, "format"
    out: dict[str, Any] = {}
    out["checkpoint_fingerprint"] = take(16)
    out["adapter_fingerprint"] = take(16)
    out["fp8_dense"] = u32()
    assert out["fp8_dense"] in (0, 1)
    assert out["fp8_dense"] == 0, "no FP8 until separately covered"
    out["w4a4_experts"] = u32()
    out["tap_mode"] = u32()
    n_taps = u32()
    out["tap_layer_ids"] = [u32() for _ in range(n_taps)]
    out["pos"] = u64()
    n_tokens = u32()
    out["tokens"] = [u32() for _ in range(n_tokens)]
    n_logits = u32()
    out["logits_raw"] = take(4 * n_logits)
    n_tensors = u64()
    assert n_tensors == 8, "the wire carries exactly the 8 canonical tensor sets"
    out["tensors"] = []
    for _ in range(n_tensors):
        kind = u32()
        assert kind == len(out["tensors"]), "tensor kinds ride in canonical order"
        n_layers = u32()
        layers = []
        for _ in range(n_layers):
            n = u64()
            layers.append(take(n))
        out["tensors"].append(layers)
    has_ring = u32()
    if has_ring:
        n = u64()
        out["drafter_ring"] = take(n)
    else:
        out["drafter_ring"] = None
    assert at == len(b), "the wire is fully consumed (no trailing bytes)"
    return out


@pytest.mark.skipif(CARGO is None, reason="cargo is not installed on this host")
def test_the_worker_wire_dump_parses_field_for_field(tmp_path):
    """The Rust worker's --wire-dump bytes pin the cross-language contract."""
    out = tmp_path / "wire.bin"
    done = _run_abi(["--wire-dump", str(out)])
    assert done.returncode == 0, done.stderr
    raw = out.read_bytes()
    parsed = _parse_wire(raw)
    assert parsed["checkpoint_fingerprint"] == bytes([0x11]) * 16
    assert parsed["adapter_fingerprint"] == bytes(16), "base adapter is all zeros"
    assert parsed["fp8_dense"] == 0, "no FP8 until separately covered"
    assert parsed["tap_layer_ids"] == [4, 13]
    assert parsed["pos"] == 42 and parsed["tokens"] == [101, 102, 103]
    assert parsed["tensors"][0] == [bytes([1, 2]), bytes([3])]
    assert parsed["drafter_ring"] == bytes([0xAA]) * 48


@pytest.mark.skipif(CARGO is None, reason="cargo is not installed on this host")
def test_the_abi_selftest_round_trips_through_the_c_archive(tmp_path):
    done = _run_abi([])
    assert done.returncode == 0, done.stderr
    assert "BARE_ABI_OK" in done.stdout


# --------------------------------------------------------------------------
# live gate: GB10 host, fresh lease, real weights.
# --------------------------------------------------------------------------


def _prompt_file(tmp_path, prompt):
    f = tmp_path / "prompt.ids"
    f.write_text(" ".join(str(t) for t in prompt))
    return f


def _serial_reference(tmp_path, prompt, max_new=64):
    """Run the untouched public driver; returns its raw id sequence."""
    golden = tmp_path / "golden.json"
    done = _run_live(
        [
            "--model",
            MODEL,
            "--dflash",
            DFLASH,
            "--serial-golden",
            str(golden),
            "--golden-prompt-file",
            str(_prompt_file(tmp_path, prompt)),
            "--golden-max-new",
            str(max_new),
        ],
        timeout=1800,
    )
    assert done.returncode == 0, done.stderr
    ids = json.loads(golden.read_text())["token_ids"]
    assert len(ids) == max_new, "the serial reference must be complete"
    return ids


class _Worker:
    """A live worker over one session's channels."""

    def __init__(self, tmp_path, name, import_kv=None):
        assert CARGO, "cargo is required for the live gate"
        assert MODEL and DFLASH, "live worker needs MODEL and DFLASH"
        session = tmp_path / name
        session.mkdir()
        lsp = Lsp1()
        self.lsp = lsp
        self.session = session
        self.req_w = lsp.writer(session / "req", "req")
        self.req_r = lsp.reader(session / "req")
        self.res_w = lsp.writer(session / "res", "res")
        self.res_r = lsp.reader(session / "res")
        self.attached = False
        cmd = [
            "--model",
            MODEL,
            "--dflash",
            DFLASH,
            "--chan-req",
            str(session / "req"),
            "--chan-res",
            str(session / "res"),
            "--chan-kv",
            str(session / "kv"),
        ]
        if import_kv is not None:
            cmd += ["--import-kv", str(import_kv)]
        self.proc = subprocess.Popen(
            [
                CARGO,
                "run",
                "--release",
                "--features",
                "live",
                "--bin",
                "bare-worker",
                "--",
                *cmd,
            ],
            cwd=WORKER,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        # The worker attaches both channels only after the model loads, so
        # file existence proves nothing (this test created them). The first
        # bounded recv() is the attach proof; a dead worker surfaces there.
        for _ in range(10):
            if self.proc.poll() is not None:
                out, err = self.proc.communicate(timeout=10)
                raise AssertionError(f"worker died at startup: {err or out}")
            time.sleep(0.2)

    def _recv_reply(self):
        try:
            rows, flags = self.lsp.recv(self.res_r)
        except AssertionError:
            if self.proc.poll() is not None:
                out, err = self.proc.communicate(timeout=10)
                raise AssertionError(f"worker died before replying: {err or out}")
            raise
        self.attached = True
        return rows, flags

    def first(self, tokens):
        self.lsp.send(self.req_w, tokens, 0)
        rows, flags = self._recv_reply()
        assert len(rows) == 1
        return rows[0], flags

    def verify(self, rows):
        self.lsp.send(self.req_w, rows, Lsp1.VERIFY)
        got, flags = self._recv_reply()
        assert len(got) == len(rows), "verify replies row for row"
        return got, flags

    def commit(self, trim, reset=False):
        flags = Lsp1.COMMIT | (Lsp1.RESET if reset else 0)
        self.lsp.send(self.req_w, [trim], flags)

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()


@pytest.mark.skipif(not LIVE, reason="live gate needs BARE_SRC, MODEL, DFLASH and a leased GB10")
def test_serial_golden_matches_the_mailbox_protocol(tmp_path):
    """Untouched CUDA serial greedy vs the mailbox-driven worker: exact."""
    prompt = [15496, 11, 15496, 11, 15496]  # stable filler; ids, never text
    ids = _serial_reference(tmp_path, prompt, max_new=64)
    worker = _Worker(tmp_path, "mailbox")
    try:
        got = []
        token, _flags = worker.first(prompt)
        got.append(token)
        for _ in range(63):
            token, _flags = worker.first([got[-1]])
            got.append(token)
        assert got == ids, "mailbox ids must match the untouched serial driver exactly"
    finally:
        worker.stop()


@pytest.mark.skipif(not LIVE, reason="live gate needs BARE_SRC, MODEL, DFLASH and a leased GB10")
def test_verify_blocks_of_7_8_and_9_rows_stay_exact(tmp_path):
    """7/8 rows ride the native verify; the 9-row block rides snapshot +
    serial replay -- each reply must equal the serial reference exactly.
    A fresh session per block size keeps chain positions independent."""
    prompt = [15496, 11, 15496, 11, 15496]
    ids = _serial_reference(tmp_path, prompt, max_new=32)
    for block in (7, 8, 9):
        worker = _Worker(tmp_path, f"verify-{block}")
        try:
            token, _flags = worker.first(prompt)
            assert token == ids[0], "FIRST anchor must match the reference"
            # Daemon flow: DRAFT k ids from the anchor, then VERIFY
            # [anchor, d1..dk]. Reply row i is the argmax after
            # rows[0..i], so row i must equal the reference ids[i + 1].
            rows = [ids[0], *ids[1:block]]
            got, _flags = worker.verify(rows)
            assert len(got) == len(rows)
            want = ids[1 : block + 1]
            assert got == want, (
                f"{block}-row verify must reproduce the reference exactly "
                f"(got {got}, want {want})"
            )
        finally:
            worker.stop()


@pytest.mark.skipif(not LIVE, reason="live gate needs BARE_SRC, MODEL, DFLASH and a leased GB10")
def test_a_mismatched_adapter_refuses_the_kv_handoff(tmp_path):
    """Export a snapshot, corrupt the adapter fingerprint in the file, and
    the fresh worker must refuse the import (nonzero exit + message)."""
    prompt = [15496, 11, 15496]
    worker = _Worker(tmp_path, "export")
    try:
        worker.lsp.send(worker.req_w, prompt, Lsp1.EXPORT_KV)
        rows, _flags = worker.lsp.recv(worker.res_r)
        assert rows, "the flagged greedy still replies before the export"
    finally:
        worker.stop()
    kv = worker.session / "kv"
    deadline = 60.0
    while not kv.exists() and deadline > 0:
        time.sleep(0.5)
        deadline -= 0.5
    assert kv.exists(), "the export never produced the kv channel"
    raw = bytearray(kv.read_bytes())
    # The channel file carries the 4096-byte LSP1 header before the wire
    # record, so the adapter fingerprint sits at 4096 + magic(4) +
    # format(4) + checkpoint(16) = 4120. Flip its first 8 bytes.
    off = 4096 + 24
    assert raw[off + 16 : off + 24] != b"FOREIGN!", "offset sanity"
    raw[off : off + 8] = b"FOREIGN!"
    kv.write_bytes(bytes(raw))
    fresh = _Worker(tmp_path, "import", import_kv=kv)
    try:
        out, err = fresh.proc.communicate(timeout=600)
        assert fresh.proc.returncode != 0, "a foreign-adapter snapshot must be refused"
        assert "adapter" in (err or "").lower(), err
    finally:
        fresh.stop()


@pytest.mark.skipif(not LIVE, reason="live gate needs BARE_SRC, MODEL, DFLASH and a leased GB10")
def test_a_discarded_pending_block_never_corrupts_the_next_turn(tmp_path):
    """FIRST -> VERIFY a 9-row block -> COMMIT-trim it away entirely ->
    the next FIRST must return exactly the reference's next greedy token."""
    prompt = [15496, 11, 15496, 11, 15496]
    ids = _serial_reference(tmp_path, prompt, max_new=8)
    worker = _Worker(tmp_path, "discard")
    try:
        first_reply, _flags = worker.first(prompt)
        assert first_reply == ids[0]
        rows = [ids[0], *([prompt[0], prompt[1], prompt[2], prompt[0]] * 2)]
        assert len(rows) == 9
        worker.verify(rows)
        worker.commit(9)  # trim = S: discard the whole speculative block
        again, _flags = worker.first([ids[0]])
        assert again == ids[1], (
            "a fully discarded verify block must leave the next turn "
            "exactly on the serial reference"
        )
    finally:
        worker.stop()
