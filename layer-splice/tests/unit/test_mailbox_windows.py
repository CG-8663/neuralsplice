"""Windows LSP1 shared-memory mailbox parity tests (Win32 CreateFileMappingW +
Named Auto-Reset Events + Dekker parked-waiter protocol at offsets 48/52)."""

from __future__ import annotations

import ctypes
import struct
import subprocess
import sys
import threading
from pathlib import Path

from layersplice import mailbox


def test_windows_can_import_layersplice_without_posix_mailbox(monkeypatch):
    monkeypatch.delenv("LSP1_SHM_DIR", raising=False)
    subprocess.run([sys.executable, "-c", """
import ctypes, errno, os, sys, tempfile
from unittest.mock import patch

sys.platform = 'win32'
if hasattr(os, 'uname'):
    del os.uname
with patch.object(ctypes, 'CDLL', side_effect=AssertionError('POSIX libc loaded')):
    from layersplice import mailbox
assert mailbox._SHM_DIR == tempfile.gettempdir()
assert mailbox._SPIN_NS == 150_000
assert mailbox._OFF_W_WAITERS == 48
assert mailbox._OFF_R_WAITERS == 52
try:
    mailbox._futex(0, mailbox.FUTEX_WAKE, 1)
except OSError as exc:
    assert exc.errno == errno.ENOSYS
else:
    raise AssertionError('Windows cannot use Linux futexes')
"""], check=True)


def test_canonical_path_hash_and_event_names_match_zig_and_c():
    p1 = r"C:\Temp\layersplice-s1\drv2a.shm"
    p2 = "c:/temp/layersplice-s1/drv2a.shm"
    p3 = "\\\\?\\" + p1
    h1 = mailbox._hash_normalized_path64(p1)
    assert h1 == mailbox._hash_normalized_path64(p2)
    assert h1 == mailbox._hash_normalized_path64(p3)

    # Independent FNV-1a 64-bit check over normalized lowercase backslash path.
    canon = b"c:\\temp\\layersplice-s1\\drv2a.shm"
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


class _FakeKernel32:
    """In-memory Win32 CreateFileW / CreateFileMappingW / MapViewOfFile /
    CreateEventW(auto-reset) fake for testing the Dekker protocol on Linux."""

    def __init__(self):
        self._lock = threading.Lock()
        self._next_handle = 100
        self._files: dict[str, ctypes.Array] = {}
        self._fhandles: dict[int, str] = {}
        self._mhandles: dict[int, ctypes.Array] = {}
        self._events_by_name: dict[str, threading.Event] = {}
        self._ehandles: dict[int, tuple[str, threading.Event]] = {}
        self.create_file_calls: list[tuple[str, int, int, int]] = []
        self.create_mapping_calls: list[int] = []
        self.map_view_calls: list[int] = []
        self.create_event_calls: list[tuple[int, int, str]] = []
        self.set_event_calls: list[str] = []
        self.wait_calls: list[tuple[str, int]] = []
        self.unmap_calls: list[int] = []
        self.close_calls: list[int] = []

    def _alloc_handle(self) -> int:
        with self._lock:
            h = self._next_handle
            self._next_handle += 1
            return h

    def CreateFileW(self, path, access, share, sec, disp, attrs, tmpl):
        self.create_file_calls.append((path, access, share, disp))
        if disp == mailbox._WIN_CREATE_ALWAYS:
            self._files[path] = (ctypes.c_ubyte * 1)()
        elif path not in self._files:
            return mailbox._WIN_INVALID_HANDLE_VALUE
        h = self._alloc_handle()
        self._fhandles[h] = path
        return h

    def SetFilePointerEx(self, fh, dist, new_pos, method):
        path = self._fhandles[fh.value]
        self._files[path] = (ctypes.c_ubyte * int(dist))()
        return 1

    def SetEndOfFile(self, fh):
        return 1

    def GetFileSizeEx(self, fh, size_ref):
        path = self._fhandles[fh.value]
        size_ref._obj.value = len(self._files[path])
        return 1

    def CreateFileMappingW(self, fh, sec, prot, sz_hi, sz_lo, name):
        self.create_mapping_calls.append(prot)
        path = self._fhandles[fh.value]
        h = self._alloc_handle()
        self._mhandles[h] = self._files[path]
        return h

    def MapViewOfFile(self, mh, access, off_hi, off_lo, nbytes):
        self.map_view_calls.append(access)
        buf = self._mhandles[mh.value]
        return ctypes.addressof(buf)

    def FlushViewOfFile(self, base, nbytes):
        return 1

    def UnmapViewOfFile(self, base):
        self.unmap_calls.append(base.value)
        return 1

    def CreateEventW(self, sec, manual_reset, initial_state, name):
        self.create_event_calls.append((manual_reset, initial_state, name))
        with self._lock:
            ev = self._events_by_name.setdefault(name, threading.Event())
        h = self._alloc_handle()
        self._ehandles[h] = (name, ev)
        return h

    def SetEvent(self, eh):
        name, ev = self._ehandles[eh.value]
        self.set_event_calls.append(name)
        ev.set()
        return 1

    def WaitForSingleObject(self, eh, wait_ms):
        name, ev = self._ehandles[eh.value]
        ms = wait_ms.value if hasattr(wait_ms, "value") else int(wait_ms)
        self.wait_calls.append((name, ms))
        timeout = None if ms == mailbox._WIN_INFINITE else ms / 1000.0
        signaled = ev.wait(timeout)
        if signaled:
            ev.clear()  # auto-reset semantics
            return 0  # WAIT_OBJECT_0
        return 0x102  # WAIT_TIMEOUT

    def CloseHandle(self, h):
        self.close_calls.append(h.value)
        return 1


def test_win32_dekker_named_auto_reset_event_protocol(monkeypatch, tmp_path):
    fake_k32 = _FakeKernel32()
    monkeypatch.setattr(mailbox, "_WINDOWS", True)
    monkeypatch.setattr(mailbox, "_kernel32", fake_k32)
    monkeypatch.setattr(mailbox, "_SHM_DIR", str(tmp_path))
    monkeypatch.setattr(mailbox, "_LOAD_ACQ", None)
    monkeypatch.setattr(mailbox, "_STORE_REL", None)
    monkeypatch.setattr(mailbox, "_LOAD_SC", None)
    monkeypatch.setattr(mailbox, "_STORE_SC", None)
    monkeypatch.setattr(mailbox, "_FETCH_ADD_SC", None)

    writer = mailbox.ChannelWriter.create("win-sess", "drv2a", (1, 1, 4), "u32")
    reader = mailbox.ChannelReader.open("win-sess", "drv2a", timeout_s=1.0)
    try:
        # Verify Win32 sharing, mapping flags, and Named Auto-Reset Events.
        for _path, _access, share, _disp in fake_k32.create_file_calls:
            assert share == mailbox._WIN_FILE_SHARE_ALL
        assert all(p == mailbox._WIN_PAGE_READWRITE for p in fake_k32.create_mapping_calls)
        assert all(a == mailbox._WIN_FILE_MAP_ALL_ACCESS for a in fake_k32.map_view_calls)
        w_name, r_name = mailbox._event_names(mailbox.channel_path("win-sess", "drv2a"))
        created_events = {(mr, init, name) for mr, init, name in fake_k32.create_event_calls}
        assert (0, 0, w_name) in created_events
        assert (0, 0, r_name) in created_events

        # Fast path: no waiters parked -> zero SetEvent syscalls.
        payload1 = struct.pack("<4I", 10, 20, 30, 40)
        writer.send_frame(payload1, (1, 1, 4))
        assert fake_k32.set_event_calls == []
        buf, shape, flags, eos = reader.recv_frame(deadline_ns=int(1e9))
        assert buf == payload1 and shape == (1, 1, 4) and flags == 0 and not eos
        assert fake_k32.set_event_calls == []
        assert writer._v.u32(mailbox._OFF_W_WAITERS) == 0
        assert writer._v.u32(mailbox._OFF_R_WAITERS) == 0

        # Parked-waiter Dekker path: force spin window to 0 so reader parks immediately
        # on Local\lsp1-<hash16>-w, then producer wakes it with SetEvent.
        monkeypatch.setattr(mailbox, "_SPIN_NS", 0)
        got: list[tuple[bytes, tuple[int, ...], int, bool]] = []
        err: list[BaseException] = []

        def consumer():
            try:
                got.append(reader.recv_frame(deadline_ns=int(2e9)))
            except BaseException as exc:
                err.append(exc)

        t = threading.Thread(target=consumer)
        t.start()
        # Wait until consumer has published w_waiters == 1 before producing.
        for _ in range(200):
            if writer._v.u32(mailbox._OFF_W_WAITERS) == 1:
                break
            threading.Event().wait(0.005)
        assert writer._v.u32(mailbox._OFF_W_WAITERS) == 1

        payload2 = struct.pack("<4I", 50, 60, 70, 80)
        writer.send_frame(payload2, (1, 1, 4), flags=mailbox.FLAG_VERIFY)
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert err == []
        assert got == [(payload2, (1, 1, 4), mailbox.FLAG_VERIFY, False)]
        assert w_name in fake_k32.set_event_calls
        assert writer._v.u32(mailbox._OFF_W_WAITERS) == 0
        assert writer._v.u32(mailbox._OFF_R_WAITERS) == 0
    finally:
        reader.close()
        writer.close()
    assert len(fake_k32.unmap_calls) == 2
