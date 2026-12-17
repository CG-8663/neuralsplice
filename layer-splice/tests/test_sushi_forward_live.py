"""Sushi monolith-forward live parity (Engine Matrix row 18).

Fail-closed: needs a built ls-worker-sushi (LS_SUSHI_BIN), a sushi
checkout (SUSHI_SRC), a served model pack (MODEL) and liblsp1.so.
Missing any fails, so the test never silently passes. Sushi is macos/
Metal-only (upstream build.zig early-returns on non-macOS), so this runs
only where a real Metal device exists. It drives the worker over a real
lsp1 mailbox (ctypes over liblsp1.so, house pattern): feed greedy input
ids, consume the produced rows, check the stream is non-empty and
well-formed. Raw-id parity vs the serial engine is a separate live gate.
"""
import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

LSP1_LIB = Path(__file__).resolve().parents[1] / "liblsp1.so"


def _session_dir(session: str) -> Path:
    """Mirror lsp1_session_dir exactly (lsp1.c:367): LSP1_SHM_DIR override,
    /tmp on macOS, /dev/shm elsewhere."""
    if sys.platform == "darwin":
        base = os.environ.get("LSP1_SHM_DIR") or "/tmp"
    else:
        base = "/dev/shm"
    return Path(base) / f"layersplice-{session}"


def _env(name):
    val = os.environ.get(name)
    if not val:
        pytest.fail(f"{name} not set; live sushi parity requires it")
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

    def create(self, path, name):
        ch = self.lib.lsp1_channel_create(
            str(path).encode(), name.encode(), 1 << 20, 4, 1)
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
        buf = (ctypes.c_char * (1 << 20))()
        shape = (ctypes.c_uint32 * 3)()
        flags = ctypes.c_uint32()
        rc = self.lib.lsp1_consume(
            chan, buf, 1 << 20, shape, ctypes.byref(flags), timeout)
        assert rc == 1, f"consume rc={rc}"
        n = shape[1]
        return [int.from_bytes(bytes(buf[i * 4:i * 4 + 4]), "little")
                for i in range(n)]


def test_sushi_forward_live():
    bin_ = Path(_env("LS_SUSHI_BIN"))
    src = Path(_env("SUSHI_SRC"))
    model = Path(_env("MODEL"))
    assert bin_.exists(), "LS_SUSHI_BIN missing"
    assert src.is_dir(), "SUSHI_SRC missing"
    assert model.is_dir(), "MODEL missing"

    cap = subprocess.run(
        [bin_, "--model", model, "--capabilities"],
        text=True, capture_output=True, check=False,
    )
    assert cap.returncode == 0, cap.stderr
    assert '"engine":"sushi"' in cap.stdout, cap.stdout
    assert '"sample":"argmax"' in cap.stdout, cap.stdout

    # The worker loops on lsp1_wait until its channels close, so Popen it,
    # create its channels at the session path it resolves, drive a frame
    # through, then terminate.
    lsp = Lsp1()
    session = "sushi-live"
    sdir = _session_dir(session)
    sdir.mkdir(parents=True, exist_ok=True)
    in_ch = lsp.create(sdir / "in.shm", "in")
    out_ch = lsp.create(sdir / "out.shm", "out")
    proc = subprocess.Popen(
        [bin_, "--model", model, "--session", session,
         "--chan-in", "in", "--chan-out", "out"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        lsp.send(in_ch, [1, 2, 3])
        rows = lsp.recv(out_ch, timeout=60.0)
        assert rows, "worker produced no rows"
    finally:
        proc.terminate()
        proc.wait(timeout=10)

def _extract_hunk(tmp_path, fname):
    """Pull one file's added lines out of sushi-ls.patch (new-file hunks)."""
    patch = Path(__file__).resolve().parents[1] / "native" / "sushi-ls.patch"
    lines, in_hunk = [], False
    for raw in patch.read_text().splitlines():
        if raw.startswith("diff --git"):
            in_hunk = fname in raw
            continue
        if in_hunk and raw.startswith("+") and not raw.startswith("+++"):
            lines.append(raw[1:])
    assert lines, f"no added lines found for {fname}"
    out = tmp_path / Path(fname).name
    out.write_text("\n".join(lines) + "\n")
    return out


def test_patch_zig_sources_ast_clean(tmp_path):
    """agent: build.zig and ls_worker.zig hunks must pass `zig ast-check`
    (catches doc-comments in bodies and syntax drift, no full build needed)."""
    zig = shutil.which("zig")
    if not zig:
        pytest.skip("zig not on PATH")
    # build.zig hunk is a fragment of an enclosing function: wrap it so the
    # outer identifiers it references are declared; then only genuine AST
    # defects (doc-comment in body, unbalanced syntax) can fail the check.
    scaffold = (
        "const std = @import(\"std\");\n"
        "fn __patch_probe(b: *std.Build, target: std.Build.ResolvedTarget,\n"
        "    optimize: std.builtin.OptimizeMode, strip: bool, macos_sdk: ?[]const u8,\n"
        "    macos_sdk_frameworks: ?[]const u8, build_options_mod: *std.Build.Module,\n"
        "    ship_engine_digest_mod: *std.Build.Module,\n"
        "    version_options_mod: *std.Build.Module, stb_mod: *std.Build.Module,\n"
        "    webp_mod: *std.Build.Module, device_mod: *std.Build.Module,\n"
        "    attachEngineDeps: anytype) void {\n"
    )
    frag = _extract_hunk(tmp_path, "build.zig").read_text()
    wrapped = tmp_path / "build_zig_probe.zig"
    wrapped.write_text(scaffold + frag + "\n}\n")
    r = subprocess.run([zig, "ast-check", str(wrapped)], capture_output=True, text=True)
    assert r.returncode == 0, f"build.zig hunk ast-check failed:\n{r.stderr}"
    worker = _extract_hunk(tmp_path, "src/ls_worker.zig")
    r = subprocess.run([zig, "ast-check", str(worker)], capture_output=True, text=True)
    assert r.returncode == 0, f"ls_worker.zig ast-check failed:\n{r.stderr}"
