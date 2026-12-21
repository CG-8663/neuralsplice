"""An NVMe tier for the decode node's resident KV prefix.

The store keeps KV bytes in fixed, 4 KiB-aligned pages of one unlinked file,
opened with O_DIRECT where the filesystem takes it. Writes and reads go
through page-aligned host buffers, so the kernel can move them without the
page cache. Contiguous pages move in one positional call. A record keeps the
CRC-32 of its bytes, and a read whose bytes differ raises.

`spill` turns a resident prefix (`wire._Prefix`) into one whose layers stay
on disk. The wire reader starts `prefetch()` when a prefix hit's descriptor
arrives, so the prefix streams off the disk while the tail streams off the
network. Each layer it restores comes back byte for byte.

The page layout, aligned staging, run coalescing and bounded read-ahead
follow PocketKV's SSD tier (github.com/karankulshrestha/pocketkv, Apache-2.0).
PocketKV also drops KV blocks with a Quest top-k selection, which can change
the output against dense attention; this tier drops nothing.
"""

from __future__ import annotations

import errno
import heapq
import mmap
import os
import secrets
import threading
import zlib
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np

from .tensor import EncodedTensor
from .wire import _Prefix

ALIGN = 4096
PAGE = 1 << 20
_PAD = 64  # every array starts on a 64-byte boundary inside a record


def aligned(nbytes: int) -> np.ndarray:
    """nbytes zeroed bytes on a page boundary (an anonymous mapping)."""
    return np.frombuffer(mmap.mmap(-1, max(nbytes, 1)), np.uint8, nbytes)


def _runs(pages: Sequence[int]):
    """(index into pages, first page, count) for each run of consecutive page ids."""
    i = 0
    while i < len(pages):
        j = i + 1
        while j < len(pages) and pages[j] == pages[j - 1] + 1:
            j += 1
        yield i, pages[i], j - i
        i = j


class KVReadError(OSError):
    """A stored record could not be read back as it was written."""


@dataclass(frozen=True)
class Record:
    pages: tuple[int, ...]
    nbytes: int
    crc: int


class BlockStore:
    """Paged KV bytes in one file under `directory`, removed from the directory at open.

    The file has no name once open, so it goes away with the descriptor and no
    prompt-derived bytes outlive the process. `direct` reports whether the
    open took O_DIRECT. One thread allocates and frees; reads may run on others.
    """

    def __init__(self, directory: str, page_bytes: int = PAGE, *, direct: bool = True):
        if page_bytes <= 0 or page_bytes % ALIGN:
            raise ValueError(f"page_bytes must be a positive multiple of {ALIGN}")
        flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
        path = os.path.join(directory, f".xkv-kv-{os.getpid()}-{secrets.token_hex(8)}")
        self.direct = direct and hasattr(os, "O_DIRECT")
        try:
            fd = os.open(path, flags | (os.O_DIRECT if self.direct else 0), 0o600)
        except OSError as e:
            if not self.direct or e.errno != errno.EINVAL:
                raise
            self.direct = False  # the filesystem refuses O_DIRECT (EINVAL at open)
            fd = os.open(path, flags, 0o600)
        os.remove(path)
        self.fd, self.page = fd, page_bytes
        self._free: list[int] = []
        self.file_pages = 0
        self.bytes_written = self.bytes_read = 0
        self._count = threading.Lock()  # read-ahead threads add to bytes_read

    @property
    def used_pages(self) -> int:
        return self.file_pages - len(self._free)

    def _alloc(self, n: int) -> tuple[int, ...]:
        take = [heapq.heappop(self._free) for _ in range(min(n, len(self._free)))]
        grow = range(self.file_pages, self.file_pages + n - len(take))
        self.file_pages += len(grow)
        return tuple(sorted((*take, *grow)))

    def free(self, rec: Record) -> None:
        for p in rec.pages:
            heapq.heappush(self._free, p)

    def write(self, parts: Sequence) -> Record:
        """Store the concatenation of parts (C-contiguous buffers) and return its record."""
        views = [memoryview(p).cast("B") for p in parts]
        n = sum(v.nbytes for v in views)
        pages = self._alloc(-(-n // self.page))
        buf = aligned(len(pages) * self.page)
        o = 0
        for v in views:
            buf[o : o + v.nbytes] = np.frombuffer(v, np.uint8)
            o += v.nbytes
        rec = Record(pages, n, zlib.crc32(buf[:n]))
        try:
            for i, first, count in _runs(pages):
                self._io(os.pwrite, buf[i * self.page : (i + count) * self.page], first * self.page)
        except BaseException:
            self.free(rec)
            raise
        self.bytes_written += len(pages) * self.page
        return rec

    def read(self, rec: Record) -> np.ndarray:
        """The record's bytes, on a page-aligned buffer of their own; raises if their CRC-32 differs."""
        buf = aligned(len(rec.pages) * self.page)
        try:
            for i, first, count in _runs(rec.pages):
                self._io(lambda fd, mv, off: os.preadv(fd, [mv], off), buf[i * self.page : (i + count) * self.page],
                         first * self.page)
        except OSError as e:
            raise KVReadError(e.errno, f"NVMe KV read failed: {e}") from e
        with self._count:
            self.bytes_read += len(rec.pages) * self.page
        data = buf[: rec.nbytes]
        if zlib.crc32(data) != rec.crc:
            raise KVReadError(errno.EIO, "NVMe KV record failed its CRC-32")
        return data

    def _io(self, call, buf: np.ndarray, offset: int) -> None:
        mv, done = memoryview(buf), 0
        while done < len(mv):
            n = call(self.fd, mv[done:], offset + done)
            if n <= 0:
                raise OSError(errno.EIO, f"KV page I/O stopped at byte {offset + done}")
            done += n

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


@dataclass(frozen=True)
class _Array:
    name: str
    dtype: str
    shape: tuple[int, ...]
    offset: int


def _layout(pair: tuple[EncodedTensor, EncodedTensor]):
    """Byte parts for one layer's K and V, and the metadata that reads them back."""
    parts, metas, o = [], [], 0
    for t in pair:
        arrays = []
        for name in sorted(t.data):
            a = np.ascontiguousarray(t.data[name])
            pad = -o % _PAD
            if pad:
                parts.append(bytes(pad))
                o += pad
            arrays.append(_Array(name, a.dtype.str, a.shape, o))
            parts.append(a)
            o += a.nbytes
        metas.append((replace(t, data={}, params=dict(t.params)), tuple(arrays)))
    return parts, tuple(metas)


def _rebuild(data: np.ndarray, metas) -> tuple[EncodedTensor, EncodedTensor]:
    out = []
    for shell, arrays in metas:
        tensors = {}
        for a in arrays:
            dt = np.dtype(a.dtype)
            count = int(np.prod(a.shape, dtype=np.int64))
            tensors[a.name] = np.frombuffer(data, dt, count, a.offset).reshape(a.shape)
        out.append(replace(shell, data=tensors, params=dict(shell.params)))
    return out[0], out[1]


class SpilledLayers(Sequence):
    """A prefix's layers on disk. `layers[i]` reads layer i, or takes it from the read-ahead."""

    def __init__(self, store: BlockStore, pool: ThreadPoolExecutor, depth: int, records, metas):
        self._store, self._pool, self._depth = store, pool, depth
        self._records, self._metas = records, metas
        self._ahead: dict[int, Future] = {}
        self._next = 0
        self.nbytes = sum(r.nbytes for r in records)

    def __len__(self) -> int:
        return len(self._records)

    def _fill(self) -> None:
        while self._next < len(self._records) and len(self._ahead) < self._depth:
            self._ahead[self._next] = self._pool.submit(self._store.read, self._records[self._next])
            self._next += 1

    def prefetch(self) -> None:
        """Start reading from layer 0, at most `depth` layers ahead of the consumer."""
        self.drain()
        self._next = 0
        self._fill()

    def __getitem__(self, i):  # type: ignore[override]
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        if not -len(self) <= i < len(self):
            raise IndexError(i)
        i %= len(self)
        job = self._ahead.pop(i, None)
        data = job.result() if job is not None else self._store.read(self._records[i])
        if job is not None:
            self._fill()
        return _rebuild(data, self._metas[i])

    def drain(self) -> None:
        """Wait for every read in flight; their bytes are dropped."""
        jobs, self._ahead = list(self._ahead.values()), {}
        for job in jobs:
            job.exception()

    def release(self) -> None:
        self.drain()
        for rec in self._records:
            self._store.free(rec)
        self._records = ()


class PrefixSpill:
    """Writes resident prefixes to a BlockStore and frees them; read-ahead runs `depth` layers deep."""

    def __init__(self, store: BlockStore, depth: int = 2):
        if depth < 0:
            raise ValueError("depth must be nonnegative")
        self.store, self.depth = store, depth
        self._pool = ThreadPoolExecutor(max(depth, 1), thread_name_prefix="xkv-kv-read")

    def spill(self, prefix: _Prefix) -> _Prefix:
        """The same prefix with its layers on disk; the caller drops the in-memory one."""
        records, metas = [], []
        try:
            for pair in prefix.layers:
                parts, meta = _layout(pair)
                records.append(self.store.write(parts))
                metas.append(meta)
        except BaseException:
            for rec in records:
                self.store.free(rec)
            raise
        layers = SpilledLayers(self.store, self._pool, self.depth, tuple(records), tuple(metas))
        return _Prefix(prefix.layout, prefix.tokens, layers, prefix.desc)

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        self.store.close()


def release(prefix: _Prefix | None) -> None:
    """Free a spilled prefix's pages; a prefix held in memory needs nothing."""
    layers = getattr(prefix, "layers", None)
    if isinstance(layers, SpilledLayers):
        layers.release()
