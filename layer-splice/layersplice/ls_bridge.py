"""lsp1 shm-channel <-> TCP bridge for multi-host LayerSplice.

Mirrors lsp1 channel frames verbatim between a POSIX-shm mailbox on this
host and a TCP socket, so a worker can live on a different machine than the
driver. Frames carry (shape, flags, payload) exactly as send_frame would
write them; END_OF_SESSION propagates and closes the pipe.

Two roles (one channel, one direction each):

  out: read local shm channel -> send frames over TCP
       python -m layersplice.ls_bridge out --session S --chan d2w \
           --to HOST:PORT

  in:  receive frames over TCP -> write local shm channel
       python -m layersplice.ls_bridge in --session S --chan d2w \
           --listen PORT --shape 1,4096 --dtype u32

'in' creates the channel file if absent (so a remote worker can attach
before the first frame arrives).
"""

from __future__ import annotations

import argparse
import ipaddress
import math
import os
import socket
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from layersplice import mailbox as mb  # noqa: E402

_HDR = struct.Struct("<6I")  # len, flags, ndim, shape0, shape1, shape2


def _send_all(sock: socket.socket, data: bytes) -> None:
    mv = memoryview(data)
    while mv:
        n = sock.send(mv)
        if n <= 0:
            raise ConnectionError("socket closed")
        mv = mv[n:]


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        chunk = sock.recv(n - len(out))
        if not chunk:
            raise ConnectionError("socket closed")
        out += chunk
    return bytes(out)


def _frame_bytes(payload: bytes, shape: tuple[int, ...], flags: int) -> bytes:
    sh = list(shape) + [0] * (3 - len(shape))
    return _HDR.pack(len(payload), flags, len(shape), *sh[:3]) + payload


def _connect_retry(host: str, port: int, timeout_s: float = 600.0) -> socket.socket:
    """Retry the TCP connect until timeout — the peer's 'in' listener may not
    be up yet, so launch order does not matter."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            return socket.create_connection((host, port), timeout=60)
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(1.0)


def run_out(session: str, chan: str, host: str, port: int) -> None:
    r = mb.ChannelReader.open(session, chan)
    sock = _connect_retry(host, port)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        while True:
            payload, shape, flags, end = r.recv_frame()
            _send_all(sock, _frame_bytes(bytes(payload), shape, flags))
            if end:
                break
    finally:
        sock.close()
        r.close()


def frame_header(header: bytes, capacity: int):
    length, flags, rank, *dims = _HDR.unpack(header)
    if not 1 <= rank <= 3 or length > capacity or length > 64 << 20:
        raise ValueError("frame exceeds channel limits")
    return length, flags, tuple(dims[:rank])


def run_in(session: str, chan: str, port: int, shape: str, dtype: str, *, bind="127.0.0.1", allow=()) -> None:
    peers = {ipaddress.ip_address(ip) for ip in allow}
    if not ipaddress.ip_address(bind).is_loopback and not peers:
        raise ValueError("non-local bind requires --allow PEER_IP")
    cap_shape = tuple(int(x) for x in shape.split(","))
    width = mb.DTYPE_SIZE[mb.DTYPE_CODE[dtype]]
    capacity = math.prod(cap_shape) * width
    path = mb.channel_path(session, chan)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((bind, port))
    srv.listen(1)
    w = None
    # Re-accept after a dead connection: port probers and dropped peers must
    # not kill the leg; a re-connected peer resumes the frame stream.
    while True:
        sock, addr = srv.accept()
        peer = ipaddress.ip_address(addr[0])
        if not (peer.is_loopback or peer in peers):
            sock.close()
            continue
        sock.settimeout(60)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            while True:
                hdr = _recv_exact(sock, _HDR.size)
                ln, flags, dims = frame_header(hdr, capacity)
                if ln != math.prod(dims) * width:
                    raise ValueError("inconsistent frame shape")
                if w is None:
                    # Attach on first frame, not at launch: the peer (bench)
                    # may create the channel after this leg started, and a
                    # file created here would be unlinked+recreated, orphaning
                    # this leg's inode.
                    if not os.path.exists(path):
                        mb.ChannelWriter.create(session, chan, cap_shape,
                                                dtype).close()
                    w = mb.ChannelWriter.attach(session, chan)
                if ln > w.info.capacity or w.info.dtype != mb.DTYPE_CODE[dtype]:
                    raise ValueError("incompatible channel")
                payload = _recv_exact(sock, ln)
                w.send_frame(payload, dims, flags, int(60e9))
                if flags & mb.FLAG_END_OF_SESSION:
                    sock.close()
                    srv.close()
                    w.close()
                    return
        except (ValueError, OSError):
            sock.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("role", choices=["out", "in"])
    ap.add_argument("--session", required=True)
    ap.add_argument("--chan", required=True)
    ap.add_argument("--to", default="", help="HOST:PORT for 'out'")
    ap.add_argument("--listen", type=int, default=0, help="port for 'in'")
    ap.add_argument("--shape", default="1,4096")
    ap.add_argument("--dtype", default="u32")
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--allow", action="append", default=[])
    a = ap.parse_args()
    if a.role == "out":
        host, port = a.to.rsplit(":", 1)
        run_out(a.session, a.chan, host, int(port))
    else:
        run_in(a.session, a.chan, a.listen, a.shape, a.dtype, bind=a.bind, allow=a.allow)


if __name__ == "__main__":
    main()
