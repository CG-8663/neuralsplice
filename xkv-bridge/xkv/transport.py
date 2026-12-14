"""XKV over a stream socket: a layer-pipelined sender and an incremental receiver.

Both sides run CRC-32 on a small thread pool beside the socket: zlib and socket
calls release the GIL, so the sender CRCs later frames while earlier ones are on
the wire, and the receiver checks arrived chunks while the next ones arrive.
"""

from __future__ import annotations

import queue
import threading
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import wire
from .tensor import EncodedTensor

_END, _ABORT = object(), object()
_IOV_MAX = 1024
CRC_THREADS = 4
FRAMES_IN_FLIGHT = 2 * CRC_THREADS  # framed (CRC queued or done) but not yet sent


class _PooledWriter(wire.Writer):
    """A Writer whose sink receives a future of each frame's parts; the CRC runs on the pool."""

    def __init__(self, sink, desc: wire.Descriptor, pool: ThreadPoolExecutor):
        self.pool = pool
        super().__init__(sink, desc)

    def _frame(self, ftype: int, *parts) -> None:
        self.sink(self.pool.submit(wire.frame, ftype, self.seq, parts))
        self.seq += 1


def send(
    sock,
    desc: wire.Descriptor,
    tokens,
    layers: Iterable[tuple[EncodedTensor, EncodedTensor]],
    tokens_per_chunk: int,
    depth: int = 2,
    states: Iterable[tuple[int, str, np.ndarray]] = (),
) -> int:
    """Stream one sequence and return the bytes sent.

    `states` are a hybrid model's recurrent states, (layer, kind, array), sent
    after the tokens. `layers` yields (K, V) in layer order, as prefill or a cache
    export produces them. A framer thread cuts layer l into frames while the
    iterator produces layer l + 1; CRC_THREADS compute frame CRCs and a sender
    thread puts finished frames on the wire in order. At most `depth` produced
    layers wait for the framer, and a layer is pulled only once it has a place.
    If the iterator raises, no END frame is sent, so the receiver sees a
    truncated stream.
    """
    layers_q: queue.Queue = queue.Queue()
    room = threading.Semaphore(depth)
    frames_q: queue.Queue = queue.Queue(maxsize=FRAMES_IN_FLIGHT)
    sent, failure = [0], []

    def sink(fut) -> None:
        if failure:
            raise failure[0]
        frames_q.put(fut)

    def sender() -> None:
        while (fut := frames_q.get()) is not _END:
            if not failure:
                try:
                    sent[0] += _sendmsg_all(sock, fut.result())
                except Exception as e:
                    failure.append(e)

    def take():
        item = layers_q.get()
        room.release()
        return item

    def framer(pool) -> None:
        item = None
        try:
            w = _PooledWriter(sink, desc, pool)
            w.tokens(tokens)
            for s in states:
                w.state(*s)
            layer = 0
            while (item := take()) is not _END and item is not _ABORT:
                w.layer(layer, *item, tokens_per_chunk)
                layer += 1
            if item is _END:
                w.end()
        except Exception as e:
            if not failure:
                failure.append(e)
            while item is not _END and item is not _ABORT:  # keep the producer unblocked
                item = take()
        finally:
            frames_q.put(_END)

    it = iter(layers)
    with ThreadPoolExecutor(CRC_THREADS, thread_name_prefix="xkv-crc") as pool:
        threads = [threading.Thread(target=framer, args=(pool,), name="xkv-frame"),
                   threading.Thread(target=sender, name="xkv-send")]  # fmt: skip
        for t in threads:
            t.start()
        try:
            while room.acquire() and not failure and (kv := next(it, _END)) is not _END:
                layers_q.put(kv)
        except BaseException:
            layers_q.put(_ABORT)
            for t in threads:
                t.join()
            raise
        layers_q.put(_END)
        for t in threads:
            t.join()
    if failure:
        raise failure[0]
    return sent[0]


class _Verifier:
    """Checks chunk CRCs on CRC_THREADS threads; results are read back in arrival order,
    so the first mismatch reported is the earliest corrupt frame."""

    def __init__(self):
        self.pool = ThreadPoolExecutor(CRC_THREADS, thread_name_prefix="xkv-verify")
        self.pending: deque = deque()

    def check(self, seq: int, header: bytes, chunk_head: bytes, targets) -> None:
        self.pending.append((seq, self.pool.submit(wire.chunk_crc_ok, header, chunk_head, targets)))

    def _pop(self) -> None:
        seq, fut = self.pending.popleft()
        if not fut.result():
            raise ValueError(f"corrupt XKV frame {seq}")

    def poll(self) -> None:
        """Read back the finished checks at the front of the queue; raise a mismatch."""
        while self.pending and self.pending[0][1].done():
            self._pop()

    def drain(self) -> None:
        """Wait for every check queued so far; raise the first mismatch."""
        while self.pending:
            self._pop()

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)


def receive(
    sock,
    on_layer: Callable[[int, EncodedTensor, EncodedTensor], None] | None = None,
    on_descriptor: Callable[[wire.Descriptor], None] | None = None,
    *,
    prefix_cache: dict | None = None,
    stats: dict | None = None,
) -> wire.Sequence:
    """Read one sequence; call on_descriptor(desc) when the descriptor arrives, and
    on_layer(l, K, V) as soon as layer l is complete and its CRCs are checked.

    The descriptor carries the prefill engine's first token, so a server can
    emit it before the KV arrives. Chunk bytes go from the socket straight
    into the layer's final arrays; their CRCs are checked beside the socket.
    """
    r = wire.Reader(prefix_cache)
    header, chunk_head = bytearray(wire.FRAME.size), bytearray(wire.CHUNK.size)
    verifier = _Verifier()
    rx = 0
    try:
        while not r.done:
            _recv_exact(sock, header)
            rx += wire.FRAME.size
            n = r.payload_len(header)
            ftype = wire.FRAME.unpack(header)[1]
            if ftype == wire.CHUNK_FRAME:
                _recv_exact(sock, chunk_head)
                rx += wire.CHUNK.size
                targets = r.chunk_targets(header, chunk_head)
                for tg in targets:
                    _recv_exact(sock, tg)
                    rx += len(tg)
                verifier.check(r.seq, bytes(header), bytes(chunk_head), targets)
                layer = r.record_chunk(chunk_head, targets)
            else:
                payload = bytearray(n)
                _recv_exact(sock, payload)
                rx += n
                layer = r.push(header, payload)
                if ftype == wire.DESCRIPTOR and on_descriptor is not None:
                    on_descriptor(r.require_desc())
            if layer is not None and on_layer is not None:
                verifier.drain()  # a delivered layer has had every CRC checked
                on_layer(layer, *r.layers[layer])
            else:
                verifier.poll()
        verifier.drain()
    finally:
        verifier.close()
    if stats is not None:
        stats["rx_bytes"] = rx
    return r.finish()


def _recv_exact(sock, buf) -> None:
    mv, o = memoryview(buf), 0
    while o < len(mv):
        n = sock.recv_into(mv[o:])
        if n == 0:
            raise ValueError("truncated XKV stream")
        o += n


def _sendmsg_all(sock, parts) -> int:
    """sendall for a frame's buffers, without joining them."""
    views = [v for v in (memoryview(p).cast("B") for p in parts) if v.nbytes]
    total, i = sum(v.nbytes for v in views), 0
    while i < len(views):
        n = sock.sendmsg(views[i : i + _IOV_MAX])
        if n == 0:
            raise ConnectionError("XKV sendmsg wrote 0 bytes with data pending")
        while n:
            step = min(n, views[i].nbytes)
            views[i], n = views[i][step:], n - step
            if not views[i].nbytes:
                i += 1
    return total
