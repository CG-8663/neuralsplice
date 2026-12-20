"""LayerSplice SPSC shared-memory activation mailbox (ABI v1, see layer-splice/ABI.md).

memfd-backed channel: 4096-byte header + contiguous payload. Producer and consumer
sync through two futex words (write_seq / read_seq) on separate cache lines. The
futex syscall pair supplies the release/acquire edge for the payload.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import mmap
import os
import platform
import struct
import sys
import tempfile
import time
from dataclasses import dataclass

MAGIC = 0x4C535031  # "LSP1"
ABI_VERSION = 1

DTYPE_FP16 = 1
DTYPE_BF16 = 2
DTYPE_FP32 = 3
DTYPE_U32 = 4
DTYPE_SIZE = {DTYPE_FP16: 2, DTYPE_BF16: 2, DTYPE_FP32: 4, DTYPE_U32: 4}
DTYPE_CODE = {"fp16": DTYPE_FP16, "bf16": DTYPE_BF16, "fp32": DTYPE_FP32,
              "u32": DTYPE_U32}
DTYPE_NAME = {v: k for k, v in DTYPE_CODE.items()}

HEADER_SIZE = 4096
_OFF_MAGIC = 0
_OFF_ABI = 4
_OFF_DTYPE = 8
_OFF_NDIM = 12
_OFF_CAPACITY = 16
_OFF_NAME = 24
_OFF_WRITE_SEQ = 64
_OFF_READ_SEQ = 128
_OFF_SHAPE = 192
_OFF_FLAGS = 204

FLAG_END_OF_SESSION = 1
FLAG_SEND_LOGITS = 2
FLAG_EXPORT_KV = 4
FLAG_VERIFY = 8
FLAG_COMMIT = 16
FLAG_RESET = 128
FLAG_DRAFT = 32
FLAG_DRAFT_PAIR = 1 << 15
FLAG_MANAGED = 1 << 20  # request {anchor, K}: the worker drafts, verifies and commits
FLAG_MANAGED_DONE = FLAG_DRAFT | FLAG_VERIFY | FLAG_COMMIT  # reply ack; a u32 stats record follows
FLAG_VERIFY_PREFIX = 1 << 29
FLAG_VERIFY_STABLE = 1 << 30
FLAG_DRAFT_ADAPTIVE = 1 << 31

# Bounded spin before futex_wait on each doorbell: steady-state producer/consumer
# handoffs complete inside the window and never take a syscall.
_SPIN_NS = 20_000

_DARWIN = sys.platform == "darwin"
_WINDOWS = sys.platform == "win32"
_SHM_DIR = os.environ.get("LSP1_SHM_DIR", tempfile.gettempdir() if _WINDOWS else "/tmp" if _DARWIN else "/dev/shm")
FUTEX_WAIT = 0
FUTEX_WAKE = 1
FUTEX_PRIVATE = 128
_SYS_FUTEX = (
    -1
    if _DARWIN or _WINDOWS
    else {"x86_64": 202, "aarch64": 98, "arm64": 98}.get(platform.machine(), -1)
)

_libc = None if _WINDOWS else ctypes.CDLL(None, use_errno=True)


def _build_atomics():
    """Native acquire/release ops on the 32-bit seq words.

    The userspace spin path never enters the kernel, so it cannot rely on the
    futex syscall for ordering: on ARM64's weak memory model a plain seq-word
    load can be satisfied before the producer's payload stores are globally
    visible (torn reads) and plain stores can be reordered past it. These
    thunks emit the real instructions — ldar/stlr on aarch64, plain mov on
    x86_64 (already acquire/release under TSO) — in a W^X-flipped thunk page,
    so no toolchain is needed. Returns (load_fn, store_fn) or None.
    """
    if _libc is None:
        return None
    mach = platform.machine()
    if mach in ("aarch64", "arm64"):
        code = (
            bytes.fromhex("00fcdf88") + bytes.fromhex("c0035fd6")  # ldar w0,[x0]; ret
            + bytes.fromhex("01fc9f88") + bytes.fromhex("c0035fd6")  # stlr w1,[x0]; ret
        )
        load_off, store_off = 0, 8
    elif mach == "x86_64":
        code = b"\x8b\x07\xc3\x89\x37\xc3"  # mov eax,[rdi];ret ; mov [rdi],esi;ret
        load_off, store_off = 0, 3
    else:
        return None
    try:
        mm = mmap.mmap(-1, mmap.PAGESIZE, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        mm[: len(code)] = code
        addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        if _libc.mprotect(
            ctypes.c_void_p(addr),
            ctypes.c_size_t(mmap.PAGESIZE),
            ctypes.c_int(mmap.PROT_READ | mmap.PROT_EXEC),
        ) != 0:
            return None
        load = ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p)(addr + load_off)
        store = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint32)(addr + store_off)
        return load, store, mm  # mm kept alive by the caller binding this tuple
    except (OSError, ValueError, BufferError):
        return None


_ATOM = _build_atomics()
if _ATOM is None:
    # No native atomics: ordering must come from the futex syscall boundary.
    _SPIN_NS = 0
    _LOAD_ACQ = None
    _STORE_REL = None
else:
    _LOAD_ACQ, _STORE_REL, _ATOM_MM = _ATOM


class _Timespec(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]


_UL_WAIT_SHARED = 3  # UL_COMPARE_AND_WAIT_SHARED: keys on the shared page
_UL_WAKE_ALL = 0x100  # ULF_WAKE_ALL
if _DARWIN:
    # xnu __ulock_wait/wake with the SHARED opcode is the macOS futex
    # equivalent — it works across processes on MAP_SHARED pages (the private
    # opcode 1 keys on the calling task and cannot wake a waiter in another
    # process; verified on M1 Ultra/Darwin 25.6). Same extern function
    # lsp1.c uses.
    _libsys = ctypes.CDLL("libSystem.B.dylib", use_errno=True)
    _ulock_wait = _libsys.__ulock_wait
    _ulock_wait.restype = ctypes.c_int
    _ulock_wait.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint32,
    ]
    _ulock_wake = _libsys.__ulock_wake
    _ulock_wake.restype = ctypes.c_int
    _ulock_wake.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint64]


def _ulock_timeout_us(timeout_ns: int | None) -> int:
    """Map a nanosecond timeout to __ulock_wait microseconds. 0 means
    wait-forever, so a timed wait clamps to [1, 0xFFFFFFFF] us."""
    if timeout_ns is None:
        return 0
    return max(min(timeout_ns // 1000, 0xFFFFFFFF), 1)


def _futex(uaddr: int, op: int, val: int, timeout_ns: int | None = None) -> int:
    if _libc is None:
        raise OSError(errno.ENOSYS, "Shared-memory mailboxes require Linux or macOS")
    if _DARWIN:
        if op == FUTEX_WAKE:
            rc = _ulock_wake(_UL_WAIT_SHARED | _UL_WAKE_ALL, uaddr, 0)
        else:
            # us=0 means wait-forever: a timed wait clamps to >=1us
            rc = _ulock_wait(_UL_WAIT_SHARED, uaddr, val, _ulock_timeout_us(timeout_ns))
        if rc < 0:
            err = ctypes.get_errno()
            if op == FUTEX_WAKE and err == errno.ENOENT:
                return 0  # no waiters parked on the word
            if err in (errno.EAGAIN, errno.ETIMEDOUT, errno.EINTR):
                return -err
            raise OSError(err, os.strerror(err))
        return rc
    ts = None
    if timeout_ns is not None:
        ts = _Timespec(*divmod(timeout_ns, 1_000_000_000))
    rc = _libc.syscall(
        ctypes.c_long(_SYS_FUTEX),
        ctypes.c_void_p(uaddr),
        ctypes.c_int(op),  # no FUTEX_PRIVATE: keys must match across processes
        ctypes.c_int(val),
        ctypes.byref(ts) if ts is not None else None,
        None,
        ctypes.c_long(0),
    )
    if rc < 0:
        err = ctypes.get_errno()
        if err in (errno.EAGAIN, errno.ETIMEDOUT, errno.EINTR):
            return -err
        raise OSError(err, os.strerror(err))
    return rc


class _ShmView:
    """mmap + typed accessors for the ABI header/payload."""

    def __init__(self, mm: mmap.mmap):
        self.mm = mm
        self.base = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        self.mv = memoryview(mm)

    def u32(self, off: int) -> int:
        return struct.unpack_from("<I", self.mv, off)[0]

    def put_u32(self, off: int, val: int) -> None:
        struct.pack_into("<I", self.mv, off, val)

    def load_acq(self, off: int) -> int:
        """Acquire load: subsequent payload loads cannot be satisfied before
        this seq-word observation is globally complete."""
        if _LOAD_ACQ is not None:
            return _LOAD_ACQ(ctypes.c_void_p(self.seq_ptr(off)))
        val = self.u32(off)
        # no native atomics: an instant-failing futex op is a syscall boundary
        # that orders this load against the payload reads that follow
        _futex(self.seq_ptr(off), FUTEX_WAIT, (val + 1) & 0xFFFFFFFF, 0)
        return val

    def store_rel(self, off: int, val: int) -> None:
        """Release store: prior payload stores are globally visible before
        this seq-word update can be observed."""
        if _STORE_REL is not None:
            _STORE_REL(ctypes.c_void_p(self.seq_ptr(off)), ctypes.c_uint32(val))
            return
        _futex(self.seq_ptr(off), FUTEX_WAIT, (self.u32(off) + 1) & 0xFFFFFFFF, 0)
        self.put_u32(off, val)

    def seq_ptr(self, off: int) -> int:
        return self.base + off

    @property
    def payload(self) -> memoryview:
        return self.mv[HEADER_SIZE:]

    def close(self) -> None:
        import gc

        self.mv.release()
        gc.collect()  # drop any lingering slice views (payload/echo) before close
        self.mm.close()


@dataclass(frozen=True)
class ChannelInfo:
    name: str
    shape: tuple[int, ...]
    dtype: int
    capacity: int


def channel_path(session: str, name: str) -> str:
    return os.path.join(_SHM_DIR, f"layersplice-{session}", f"{name}.shm")


def session_dir(session: str) -> str:
    return os.path.join(_SHM_DIR, f"layersplice-{session}")


def _capacity(shape: tuple[int, ...], dtype: int) -> int:
    n = DTYPE_SIZE[dtype]
    for d in shape:
        n *= d
    return n


def _open_view(session, name, timeout_s):
    path = channel_path(session, name)
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with open(path, 'r+b') as channel:
                if os.fstat(channel.fileno()).st_size >= HEADER_SIZE:
                    view = _ShmView(mmap.mmap(channel.fileno(), 0))
                    if view.load_acq(_OFF_MAGIC) == MAGIC and view.u32(_OFF_ABI) == ABI_VERSION:
                        shape = struct.unpack_from("<III", view.mv, _OFF_SHAPE)[:view.u32(_OFF_NDIM)]
                        cap = struct.unpack_from("<Q", view.mv, _OFF_CAPACITY)[0]
                        if cap <= len(view.mv) - HEADER_SIZE:
                            return view, shape, cap
                    view.close()
        except FileNotFoundError:
            if time.monotonic() >= deadline:
                raise
        if time.monotonic() >= deadline:
            raise ValueError(f"{path}: mailbox magic/abi not initialised")
        time.sleep(0.001)


class ChannelWriter:
    """Producer end. Owns magic/header/payload writes and the write_seq doorbell."""

    def __init__(self, view: _ShmView, info: ChannelInfo):
        self._v = view
        self.info = info
        self._seq = view.load_acq(_OFF_WRITE_SEQ)

    @classmethod
    def attach(cls, session: str, name: str, timeout_s: float = 30.0) -> ChannelWriter:
        """Open an existing channel as the producer (the channel file was
        created by the planner/driver)."""
        view, shape, cap = _open_view(session, name, timeout_s)
        return cls(view, ChannelInfo(name, tuple(shape), view.u32(_OFF_DTYPE), cap))

    @classmethod
    def create(cls, session: str, name: str, shape: tuple[int, ...], dtype: str) -> ChannelWriter:
        dt = DTYPE_CODE[dtype]
        cap = _capacity(shape, dt)
        os.makedirs(session_dir(session), mode=0o700, exist_ok=True)
        path = channel_path(session, name)
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
        os.ftruncate(fd, HEADER_SIZE + cap)
        view = _ShmView(mmap.mmap(fd, HEADER_SIZE + cap))
        os.close(fd)
        view.put_u32(_OFF_ABI, ABI_VERSION)
        view.put_u32(_OFF_DTYPE, dt)
        view.put_u32(_OFF_NDIM, len(shape))
        view.mm[16:24] = struct.pack("<Q", cap)
        nb = name.encode()[:23]
        view.mm[_OFF_NAME : _OFF_NAME + 24] = nb + b"\0" * (24 - len(nb))
        sh = list(shape) + [0] * (3 - len(shape))
        struct.pack_into("<III", view.mv, _OFF_SHAPE, *sh[:3])
        view.put_u32(_OFF_WRITE_SEQ, 0)
        view.put_u32(_OFF_READ_SEQ, 0)
        view.put_u32(_OFF_FLAGS, 0)
        view.store_rel(_OFF_MAGIC, MAGIC)
        return cls(view, ChannelInfo(name, shape, dt, cap))

    def _wait_slot_free(self, deadline_ns: int | None) -> None:
        """Single-slot backpressure: do not overwrite until consumer acked.

        Slot-free is read_seq == write_seq (consumer caught up), not
        read_seq == this writer's last seq — other producers (e.g. the Zig
        drive process) may have advanced write_seq between our sends."""
        # deadline_ns is a relative budget; track an absolute end so the
        # Darwin poll path (which gets re-invoked each iteration) actually
        # expires instead of re-arming the full duration every 64us slice.
        end_ns = (time.monotonic_ns() + deadline_ns
                  if deadline_ns is not None else None)
        while True:
            wsq = self._v.load_acq(_OFF_WRITE_SEQ)
            obs = self._v.load_acq(_OFF_READ_SEQ)
            if obs == wsq:
                return
            spin_end = time.monotonic_ns() + _SPIN_NS
            while obs != wsq and time.monotonic_ns() < spin_end:
                wsq = self._v.load_acq(_OFF_WRITE_SEQ)
                obs = self._v.load_acq(_OFF_READ_SEQ)
            if obs == wsq:
                return
            rem = (end_ns - time.monotonic_ns()) if end_ns is not None else None
            if rem is not None and rem <= 0:
                raise TimeoutError(f"consumer has not acked seq {wsq}")
            # Sleep while read_seq still holds the un-acked value we observed.
            # Passing a fresh load here would sleep until it changes AGAIN —
            # the lost-wake that parked producer and consumer on each other.
            rc = _futex(self._v.seq_ptr(_OFF_READ_SEQ), FUTEX_WAIT, obs, rem)
            if rc == -errno.ETIMEDOUT:
                raise TimeoutError(f"consumer has not acked seq {wsq}")

    def send(
        self, buf: bytes | memoryview, deadline_ns: int | None = None, *, last: bool = False
    ) -> int:
        if len(buf) != self.info.capacity:
            raise ValueError(f"payload {len(buf)}B != channel capacity {self.info.capacity}B")
        return self.send_frame(buf, self.info.shape,
                               FLAG_END_OF_SESSION if last else 0, deadline_ns)

    def send_frame(
        self,
        buf: bytes | memoryview,
        shape: tuple[int, ...],
        flags: int = 0,
        deadline_ns: int | None = None,
    ) -> int:
        """Variable-length record: per-record shape + flags are released to the
        consumer with the seq bump, so a record may be smaller than capacity.
        """
        if len(buf) > self.info.capacity:
            raise ValueError(f"payload {len(buf)}B > channel capacity {self.info.capacity}B")
        self._wait_slot_free(deadline_ns)
        self._v.payload[: len(buf)] = buf
        sh = list(shape) + [0] * (3 - len(shape))
        struct.pack_into("<III", self._v.mv, _OFF_SHAPE, *sh[:3])
        self._v.put_u32(_OFF_NDIM, min(len(shape), 3))
        self._v.put_u32(_OFF_FLAGS, flags)
        self._seq = (self._v.load_acq(_OFF_WRITE_SEQ) + 1) & 0xFFFFFFFF
        self._v.store_rel(_OFF_WRITE_SEQ, self._seq)
        _futex(self._v.seq_ptr(_OFF_WRITE_SEQ), FUTEX_WAKE, 1)
        return self._seq

    def finish(self) -> None:
        """Publish EOS as a sentinel write_seq bump: guaranteed to wake a
        consumer parked in futex_wait, no lost-wake race. Prefer send(last=True)
        on the final real payload; finish() is for empty tails."""
        self._v.put_u32(_OFF_FLAGS, FLAG_END_OF_SESSION)
        self._seq = (self._v.load_acq(_OFF_WRITE_SEQ) + 1) & 0xFFFFFFFF
        self._v.store_rel(_OFF_WRITE_SEQ, self._seq)
        _futex(self._v.seq_ptr(_OFF_WRITE_SEQ), FUTEX_WAKE, 1)

    def close(self) -> None:
        self._v.close()


class ChannelReader:
    """Consumer end. Owns read_seq ack."""

    def __init__(self, view: _ShmView, info: ChannelInfo):
        self._v = view
        self.info = info
        self._seen = 0

    @classmethod
    def open(cls, session: str, name: str, timeout_s: float = 30.0,
             *, skip_existing: bool = False) -> ChannelReader:
        """Open an existing channel as the consumer. With skip_existing the
        consumer cursor starts at the live write_seq — records produced before
        this open are never delivered (used by a stage that takes over a
        channel's consumer role mid-session)."""
        view, shape, cap = _open_view(session, name, timeout_s)
        reader = cls(view, ChannelInfo(name, tuple(shape), view.u32(_OFF_DTYPE), cap))
        reader._seen = view.load_acq(_OFF_WRITE_SEQ if skip_existing else _OFF_READ_SEQ)
        if skip_existing:
            # release the pending slot: without this ack a skipped record
            # keeps the single-slot channel full and the producer wedges
            # in _wait_slot_free forever
            view.store_rel(_OFF_READ_SEQ, reader._seen)
            _futex(view.seq_ptr(_OFF_READ_SEQ), FUTEX_WAKE, 1)
        return reader

    def peek(self, deadline_ns: int | None = None) -> tuple[memoryview, bool]:
        """Wait for the next write_seq; return (payload view, end_of_session).

        The view aliases the channel's payload region and stays valid until
        ack(): the producer may not overwrite the slot before the read_seq ack.
        You MUST call ack() once the data has been consumed.
        """
        end_ns = (time.monotonic_ns() + deadline_ns
                  if deadline_ns is not None else None)
        while True:
            seq = self._v.load_acq(_OFF_WRITE_SEQ)
            if seq != self._seen:
                break
            spin_end = time.monotonic_ns() + _SPIN_NS
            while self._v.load_acq(_OFF_WRITE_SEQ) == seq and time.monotonic_ns() < spin_end:
                pass
            if self._v.load_acq(_OFF_WRITE_SEQ) != seq:
                continue
            rem = (end_ns - time.monotonic_ns()) if end_ns is not None else None
            if rem is not None and rem <= 0:
                raise TimeoutError("no produce within deadline")
            rc = _futex(self._v.seq_ptr(_OFF_WRITE_SEQ), FUTEX_WAIT, seq, rem)
            if rc == -errno.ETIMEDOUT:
                raise TimeoutError("no produce within deadline")
        end = bool(self._v.u32(_OFF_FLAGS) & FLAG_END_OF_SESSION)
        self._seen = seq
        return self._v.payload[: self.info.capacity], end

    def peek_frame(self, deadline_ns: int | None = None) -> tuple[memoryview, tuple[int, ...], int, bool]:
        """Like peek() but returns a variable-length record: (payload view sized
        by the per-record shape, shape, flags, end_of_session). Shape and flags
        are released with the seq bump, so reading them after the acquire load
        of write_seq is safe. The view stays valid until ack()."""
        self.peek(deadline_ns)
        ndim = self._v.u32(_OFF_NDIM)
        shape = struct.unpack_from("<III", self._v.mv, _OFF_SHAPE)[:ndim]
        flags = self._v.u32(_OFF_FLAGS)
        n = DTYPE_SIZE[self.info.dtype]
        for d in shape:
            n *= d
        if n == 0:
            # lsp1 producers may encode rank-1 records with trailing zero
            # dims ({1,1,0}); the C consumer ignores zero dims — match that.
            shape = tuple(d for d in shape if d) or (1,)
            n = DTYPE_SIZE[self.info.dtype]
            for d in shape:
                n *= d
        end = bool(flags & FLAG_END_OF_SESSION)
        return self._v.payload[:n], tuple(shape), flags, end

    def recv_frame(self, deadline_ns: int | None = None) -> tuple[bytes, tuple[int, ...], int, bool]:
        """Copy-out variant of peek_frame: (payload bytes, shape, flags, eos)."""
        view, shape, flags, end = self.peek_frame(deadline_ns)
        out = bytes(view)
        self.ack()
        return out, shape, flags, end

    def ack(self) -> None:
        """Publish read_seq = last seen write_seq, releasing the slot."""
        self._v.store_rel(_OFF_READ_SEQ, self._seen)
        _futex(self._v.seq_ptr(_OFF_READ_SEQ), FUTEX_WAKE, 1)

    def recv(self, deadline_ns: int | None = None, *, copy: bool = True) -> tuple[memoryview, bool]:
        """Wait, copy the payload out, ack, return (bytes view, end_of_session).

        Safe default: the copy happens before the ack, so the producer can never
        overwrite data the caller holds. For in-place zero-copy reads use
        peek()/ack() instead.
        """
        view, end = self.peek(deadline_ns)
        out = memoryview(bytes(view))
        self.ack()
        return out, end

    def close(self) -> None:
        self._v.close()


def destroy(session: str, name: str | None = None) -> None:
    """Remove channel files (and the session dir if empty/name is None)."""
    d = session_dir(session)
    if name is not None:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(channel_path(session, name))
        return
    if not os.path.isdir(d):
        return
    for f in os.listdir(d):
        os.unlink(os.path.join(d, f))
    os.rmdir(d)
