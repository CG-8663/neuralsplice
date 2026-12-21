"""Windows LSP1 shared-memory mailbox parity tests (Win32 CreateFileMappingW +
Named Auto-Reset Events + Dekker parked-waiter protocol at offsets 48/52)."""

from __future__ import annotations

import contextlib
import ctypes
import errno
import mmap
import os
import platform
import select
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest

from layersplice import mailbox


def _build_host_seq_cst_atomics():
    """Real hardware acquire/release/seq_cst/fetch_add thunks for the Linux host
    so the cross-process Win32 Dekker test exercises genuine CPU atomic barriers
    across two OS processes."""
    libc = ctypes.CDLL(None, use_errno=True)
    mach = platform.machine().lower()
    if mach in ("x86_64", "amd64"):
        # SysV x86-64 ABI (rdi=arg1, esi=arg2, eax=ret):
        #   0x00: mov eax,[rdi]; ret
        #   0x03: mov [rdi],esi; ret
        #   0x06: xchg [rdi],esi; ret
        #   0x09: mfence; mov eax,[rdi]; ret
        #   0x0f: mov eax,esi; lock xadd [rdi],eax; ret
        code = bytes.fromhex("8b07c38937c38737c30faef08b07c389f0f00fc107c3")
        offs = (0, 3, 6, 9, 15)
    elif mach in ("aarch64", "arm64"):
        code = bytes.fromhex(
            "00fcdf88c0035fd6"
            "01fc9f88c0035fd6"
            "01fc9f88bf3b03d5c0035fd6"
            "bf3b03d500fcdf88c0035fd6"
            "02fc5f884300010b03fc0488a4ffff35e003022ac0035fd6"
        )
        offs = (0, 8, 16, 28, 40)
    else:
        pytest.skip(f"unsupported host architecture for hardware atomic thunks: {mach}")
    mm = mmap.mmap(-1, mmap.PAGESIZE, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    mm[: len(code)] = code
    addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    rc = libc.mprotect(
        ctypes.c_void_p(addr),
        ctypes.c_size_t(mmap.PAGESIZE),
        ctypes.c_int(mmap.PROT_READ | mmap.PROT_EXEC),
    )
    assert rc == 0
    return (
        ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p)(addr + offs[0]),
        ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint32)(addr + offs[1]),
        ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint32)(addr + offs[2]),
        ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p)(addr + offs[3]),
        ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32)(addr + offs[4]),
        mm,
    )


def test_windows_can_import_layersplice_without_posix_mailbox(monkeypatch, tmp_path):
    temp_dir = tmp_path / "win_temp"
    tmpdir = tmp_path / "posix_tmpdir"
    temp_dir.mkdir()
    tmpdir.mkdir()
    env = dict(os.environ)
    env.pop("LSP1_SHM_DIR", None)
    env["TMPDIR"] = str(tmpdir)
    env["TEMP"] = str(temp_dir)
    env["TMP"] = str(tmp_path / "win_tmp")
    subprocess.run([sys.executable, "-c", f"""
import ctypes, errno, os, sys, tempfile
from unittest.mock import patch

sys.platform = 'win32'
if hasattr(os, 'uname'):
    del os.uname
with patch.object(ctypes, 'CDLL', side_effect=AssertionError('POSIX libc loaded')):
    from layersplice import mailbox
assert mailbox._SHM_DIR == {str(temp_dir)!r}
assert mailbox._SPIN_NS == 150_000
assert mailbox._OFF_W_WAITERS == 48
assert mailbox._OFF_R_WAITERS == 52
try:
    mailbox._futex(0, mailbox.FUTEX_WAKE, 1)
except OSError as exc:
    assert exc.errno == errno.ENOSYS
else:
    raise AssertionError('Windows cannot use Linux futexes')
"""], check=True, env=env)


def test_shm_dir_precedence_aligns_python_c_and_zig(tmp_path):
    """Distinct TMPDIR/TEMP/TMP roots: Windows selects TEMP (never TMPDIR),
    honors nonempty LSP1_SHM_DIR first, falls through empty overrides, and
    handles non-ASCII directory paths."""
    d_tmpdir = str(tmp_path / "posix-tmpdir")
    d_temp = str(tmp_path / "win-temp-café-日本語")
    d_tmp = str(tmp_path / "win-tmp")
    d_override = str(tmp_path / "override-café")

    # Distinct writable TMPDIR and TEMP -> Windows chooses TEMP (matching C & Zig).
    assert mailbox._resolve_shm_dir(
        {"TMPDIR": d_tmpdir, "TEMP": d_temp + "\\", "TMP": d_tmp},
        is_windows=True, is_darwin=False,
    ) == d_temp
    # Empty LSP1_SHM_DIR falls through to TEMP.
    assert mailbox._resolve_shm_dir(
        {"LSP1_SHM_DIR": "", "TMPDIR": d_tmpdir, "TEMP": d_temp, "TMP": d_tmp},
        is_windows=True, is_darwin=False,
    ) == d_temp
    # Empty TEMP falls through to TMP.
    assert mailbox._resolve_shm_dir(
        {"TMPDIR": d_tmpdir, "TEMP": "", "TMP": d_tmp + "/"},
        is_windows=True, is_darwin=False,
    ) == d_tmp
    # Nonempty LSP1_SHM_DIR wins on every OS.
    assert mailbox._resolve_shm_dir(
        {"LSP1_SHM_DIR": d_override + "/", "TEMP": d_temp, "TMPDIR": d_tmpdir},
        is_windows=True, is_darwin=False,
    ) == d_override
    assert mailbox._resolve_shm_dir(
        {"LSP1_SHM_DIR": "", "TEMP": d_temp},
        is_windows=False, is_darwin=False,
    ) == "/dev/shm"
    assert mailbox._resolve_shm_dir(
        {"LSP1_SHM_DIR": "", "TEMP": d_temp},
        is_windows=False, is_darwin=True,
    ) == "/tmp"


def test_canonical_path_hash_and_event_names_match_zig_and_c():
    for p1, p2, canon in (
        (
            r"C:\Temp\layersplice-s1\drv2a.shm",
            "c:/temp/layersplice-s1/drv2a.shm",
            b"c:\\temp\\layersplice-s1\\drv2a.shm",
        ),
        (
            r"C:\Temp\café-日本語\layersplice-s1\drv2a.shm",
            "c:/temp/café-日本語/layersplice-s1/drv2a.shm",
            "c:\\temp\\café-日本語\\layersplice-s1\\drv2a.shm".encode(),
        ),
    ):
        p3 = "\\\\?\\" + p1
        h1 = mailbox._hash_normalized_path64(p1)
        assert h1 == mailbox._hash_normalized_path64(p2)
        assert h1 == mailbox._hash_normalized_path64(p3)

        expected = 0xCBF29CE484222325
        for b in canon:
            expected = ((expected ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        assert h1 == expected

        w_name, r_name = mailbox._event_names(p1)
        assert w_name == f"Local\\lsp1-{expected:016x}-w"
        assert r_name == f"Local\\lsp1-{expected:016x}-r"
        assert len(w_name) == 29 and len(r_name) == 29


def test_no_wait_on_address_in_lsp1_or_mailbox():
    root = Path(__file__).resolve().parents[2]
    for rel in ("layersplice/mailbox.py", "native/lsp1.c"):
        text = (root / rel).read_text()
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith(("#", "*", "//", "/*", "\"", "WaitOnAddress")):
                continue
            assert "WaitOnAddress(" not in stripped, f"{rel}: forbidden WaitOnAddress call"
            assert "WakeByAddressSingle(" not in stripped, f"{rel}: forbidden WakeByAddressSingle call"


def test_windows_fails_closed_when_native_seq_cst_atomics_unavailable(monkeypatch, tmp_path):
    """If VirtualAlloc/VirtualProtect refuses executable pages on Windows,
    opening or creating a channel MUST fail closed before touching files —
    never silently degrade to non-atomic struct reads/writes."""
    called_create_file = []

    class _BlockedK32:
        def VirtualAlloc(self, *args):
            return 0

        def VirtualProtect(self, *args):
            return 0

        def CreateFileW(self, *args):
            called_create_file.append(args)
            return mailbox._WIN_INVALID_HANDLE_VALUE

    k32 = _BlockedK32()
    assert mailbox._build_win_atomics(k32) is None

    monkeypatch.setattr(mailbox, "_WINDOWS", True)
    monkeypatch.setattr(mailbox, "_kernel32", k32)
    monkeypatch.setattr(mailbox, "_SHM_DIR", str(tmp_path))
    monkeypatch.setattr(mailbox, "_LOAD_ACQ", None)
    monkeypatch.setattr(mailbox, "_STORE_REL", None)
    monkeypatch.setattr(mailbox, "_LOAD_SC", None)
    monkeypatch.setattr(mailbox, "_STORE_SC", None)
    monkeypatch.setattr(mailbox, "_FETCH_ADD_SC", None)

    with pytest.raises(OSError) as excinfo:
        mailbox.ChannelWriter.create("win-fail-closed", "drv2a", (1, 1, 4), "u32")
    assert excinfo.value.errno == errno.ENOSYS
    assert called_create_file == []


class _CrossProcessFakeKernel32:
    """File-backed MAP_SHARED + cross-process pipe-backed Named Auto-Reset Events
    so two forked OS processes execute the exact Win32 Dekker protocol over real
    shared physical memory and real hardware seq_cst atomic instructions."""

    def __init__(self, event_pipes: dict[str, tuple[int, int]]):
        self._event_pipes = event_pipes
        self._next_handle = 100
        self._fhandles: dict[int, int] = {}
        self._mhandles: dict[int, tuple[int, int]] = {}
        self._views: dict[int, mmap.mmap] = {}
        self._ehandles: dict[int, str] = {}
        self.create_file_calls: list[tuple[str, int, int, int]] = []
        self.create_mapping_calls: list[int] = []
        self.map_view_calls: list[int] = []
        self.create_event_calls: list[tuple[int, int, str]] = []
        self.set_event_calls: list[str] = []
        self.wait_calls: list[tuple[str, int]] = []
        self.unmap_calls: list[int] = []

    def _alloc(self) -> int:
        h = self._next_handle
        self._next_handle += 1
        return h

    def CreateFileW(self, path, access, share, sec, disp, attrs, tmpl):
        self.create_file_calls.append((path, access, share, disp))
        if disp == mailbox._WIN_CREATE_ALWAYS:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
        else:
            try:
                fd = os.open(path, os.O_RDWR)
            except FileNotFoundError:
                ctypes.set_last_error(mailbox._WIN_ERROR_FILE_NOT_FOUND)
                return mailbox._WIN_INVALID_HANDLE_VALUE
        h = self._alloc()
        self._fhandles[h] = fd
        return h

    def SetFilePointerEx(self, fh, dist, new_pos, method):
        os.ftruncate(self._fhandles[fh.value], int(dist))
        return 1

    def SetEndOfFile(self, fh):
        return 1

    def GetFileSizeEx(self, fh, size_ref):
        size_ref._obj.value = os.fstat(self._fhandles[fh.value]).st_size
        return 1

    def CreateFileMappingW(self, fh, sec, prot, sz_hi, sz_lo, name):
        self.create_mapping_calls.append(prot)
        fd = self._fhandles[fh.value]
        size = ((sz_hi << 32) | sz_lo) or os.fstat(fd).st_size
        dup_fd = os.dup(fd)
        h = self._alloc()
        self._mhandles[h] = (dup_fd, size)
        return h

    def MapViewOfFile(self, mh, access, off_hi, off_lo, nbytes):
        self.map_view_calls.append(access)
        dup_fd, size = self._mhandles[mh.value]
        mm = mmap.mmap(dup_fd, nbytes or size, flags=mmap.MAP_SHARED,
                       prot=mmap.PROT_READ | mmap.PROT_WRITE)
        addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        self._views[addr] = mm
        return addr

    def FlushViewOfFile(self, base, nbytes):
        return 1

    def UnmapViewOfFile(self, base):
        self.unmap_calls.append(base.value)
        mm = self._views.pop(base.value, None)
        if mm is not None:
            mm.close()
        return 1

    def CreateEventW(self, sec, manual_reset, initial_state, name):
        self.create_event_calls.append((manual_reset, initial_state, name))
        assert name in self._event_pipes, f"unexpected event name {name}"
        h = self._alloc()
        self._ehandles[h] = name
        return h

    def SetEvent(self, eh):
        name = self._ehandles[eh.value]
        self.set_event_calls.append(name)
        _rfd, wfd = self._event_pipes[name]
        with contextlib.suppress(BlockingIOError):
            os.write(wfd, b"\x01")
        return 1

    def WaitForSingleObject(self, eh, wait_ms):
        name = self._ehandles[eh.value]
        ms = wait_ms.value if hasattr(wait_ms, "value") else int(wait_ms)
        self.wait_calls.append((name, ms))
        rfd, _wfd = self._event_pipes[name]
        timeout = None if ms == mailbox._WIN_INFINITE else ms / 1000.0
        ready, _, _ = select.select([rfd], [], [], timeout)
        if not ready:
            return 0x102  # WAIT_TIMEOUT
        # Auto-reset semantics: drain pending wake tokens once woken.
        while True:
            try:
                if not os.read(rfd, 64):
                    break
            except BlockingIOError:
                break
        return 0  # WAIT_OBJECT_0

    def CloseHandle(self, h):
        hv = h.value
        if hv in self._fhandles:
            os.close(self._fhandles.pop(hv))
        elif hv in self._mhandles:
            dup_fd, _ = self._mhandles.pop(hv)
            os.close(dup_fd)
        else:
            self._ehandles.pop(hv, None)
        return 1


def _make_nonblocking_pipe() -> tuple[int, int]:
    rfd, wfd = os.pipe()
    os.set_blocking(rfd, False)
    os.set_blocking(wfd, False)
    return rfd, wfd


def test_win32_cross_process_dekker_wake_both_directions_and_non_ascii_path(monkeypatch, tmp_path):
    """Separate-process (os.fork) test over real MAP_SHARED pages and real
    hardware seq_cst atomic instructions, under a non-ASCII directory path:
      1. Fast path (peer spinning / unparked): zero SetEvent calls.
      2. Consumer-parked wake (-w): child parks on w_waiters==1, parent wakes it.
      3. Producer-parked backpressure wake (-r): parent fills slot 1, parks on
         slot 2 with r_waiters==1, child consumes + acks and wakes parent."""
    load_acq, store_rel, store_sc, load_sc, fetch_add_sc, _atom_mm = _build_host_seq_cst_atomics()

    shm_root = tmp_path / "café-日本語"
    shm_root.mkdir()
    sess = "win-xproc"
    chan_name = "drv2a"
    chan_path = os.path.join(str(shm_root), f"layersplice-{sess}", f"{chan_name}.shm")
    w_name, r_name = mailbox._event_names(chan_path)

    w_pipe = _make_nonblocking_pipe()
    r_pipe = _make_nonblocking_pipe()
    ctl_r, ctl_w = os.pipe()
    k32 = _CrossProcessFakeKernel32({w_name: w_pipe, r_name: r_pipe})

    monkeypatch.setattr(mailbox, "_WINDOWS", True)
    monkeypatch.setattr(mailbox, "_kernel32", k32)
    monkeypatch.setattr(mailbox, "_SHM_DIR", str(shm_root))
    monkeypatch.setattr(mailbox, "_LOAD_ACQ", load_acq)
    monkeypatch.setattr(mailbox, "_STORE_REL", store_rel)
    monkeypatch.setattr(mailbox, "_STORE_SC", store_sc)
    monkeypatch.setattr(mailbox, "_LOAD_SC", load_sc)
    monkeypatch.setattr(mailbox, "_FETCH_ADD_SC", fetch_add_sc)

    writer = mailbox.ChannelWriter.create(sess, chan_name, (1, 1, 4), "u32")
    try:
        # Verify Win32 sharing, mapping, and Named Auto-Reset Event flags.
        for _path, _access, share, _disp in k32.create_file_calls:
            assert share == mailbox._WIN_FILE_SHARE_ALL
        assert all(p == mailbox._WIN_PAGE_READWRITE for p in k32.create_mapping_calls)
        assert all(a == mailbox._WIN_FILE_MAP_ALL_ACCESS for a in k32.map_view_calls)
        created_events = {(mr, init, name) for mr, init, name in k32.create_event_calls}
        assert (0, 0, w_name) in created_events
        assert (0, 0, r_name) in created_events

        p1 = struct.pack("<4I", 1, 2, 3, 4)
        p2 = struct.pack("<4I", 10, 20, 30, 40)
        p3 = struct.pack("<4I", 100, 200, 300, 400)
        p4 = struct.pack("<4I", 7, 8, 9, 10)

        # Phase 1 (fast path, no parked consumer): zero SetEvent calls.
        writer.send_frame(p1, (1, 1, 4))
        assert k32.set_event_calls == []

        # Force immediate park for Phases 2 and 3 so both Dekker paths execute.
        monkeypatch.setattr(mailbox, "_SPIN_NS", 0)

        pid = os.fork()
        if pid == 0:
            try:
                os.close(ctl_r)
                reader = mailbox.ChannelReader.open(sess, chan_name, timeout_s=2.0)
                # Consume Phase 1 payload.
                b1, sh1, fl1, eos1 = reader.recv_frame(deadline_ns=int(3e9))
                assert b1 == p1 and sh1 == (1, 1, 4) and fl1 == 0 and not eos1

                # Phase 2: park in wait_park on w_waiters == 1; parent wakes via -w.
                b2, sh2, fl2, eos2 = reader.recv_frame(deadline_ns=int(3e9))
                assert b2 == p2 and sh2 == (1, 1, 4) and fl2 == mailbox.FLAG_VERIFY and not eos2

                # Phase 3: wait until parent has filled p3 AND parked on p4 (r_waiters == 1).
                deadline = time.monotonic() + 3.0
                while reader._v.load_seq_cst(mailbox._OFF_R_WAITERS) != 1:
                    assert time.monotonic() < deadline, "parent did not park on r_waiters"
                    time.sleep(0.005)
                # Consuming p3 triggers ack() -> SetEvent(-r) waking parent!
                b3, _, _, _ = reader.recv_frame(deadline_ns=int(3e9))
                assert b3 == p3
                assert r_name in k32.set_event_calls
                # Now receive p4 that parent published after waking from -r.
                b4, _, _, eos4 = reader.recv_frame(deadline_ns=int(3e9))
                assert b4 == p4 and eos4
                assert reader._v.load_seq_cst(mailbox._OFF_W_WAITERS) == 0
                assert reader._v.load_seq_cst(mailbox._OFF_R_WAITERS) == 0
                reader.close()
                os.write(ctl_w, b"OK")
                os._exit(0)
            except BaseException as exc:
                os.write(ctl_w, f"ERR:{exc!r}".encode()[:200])
                os._exit(1)

        os.close(ctl_w)
        # Phase 2 (parent): wait until child has consumed p1 and parked on w_waiters == 1.
        deadline = time.monotonic() + 3.0
        while writer._v.load_seq_cst(mailbox._OFF_W_WAITERS) != 1:
            assert time.monotonic() < deadline, "child did not park on w_waiters"
            time.sleep(0.005)
        writer.send_frame(p2, (1, 1, 4), flags=mailbox.FLAG_VERIFY, deadline_ns=int(3e9))
        assert w_name in k32.set_event_calls

        # Phase 3 (parent): wait for child to ack p2, then send p3 (fills slot)
        # and immediately send p4 (parks on r_waiters == 1 until child wakes via -r).
        writer.send_frame(p3, (1, 1, 4), deadline_ns=int(3e9))
        writer.send_frame(p4, (1, 1, 4), flags=mailbox.FLAG_END_OF_SESSION, deadline_ns=int(3e9))
        assert any(name == r_name for name, _ms in k32.wait_calls)

        _, status = os.waitpid(pid, 0)
        msg = os.read(ctl_r, 256)
        os.close(ctl_r)
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, msg.decode(errors="replace")
        assert msg == b"OK"
        assert writer._v.load_seq_cst(mailbox._OFF_W_WAITERS) == 0
        assert writer._v.load_seq_cst(mailbox._OFF_R_WAITERS) == 0
    finally:
        writer.close()
        for fd in (*w_pipe, *r_pipe):
            os.close(fd)
    assert len(k32.unmap_calls) == 1
