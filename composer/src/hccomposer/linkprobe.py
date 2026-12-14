from __future__ import annotations

import json
import math
import os
import re
import socket
import socketserver
import struct
import subprocess
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, cast

from hccomposer.http_limits import BoundedThreads
from hccomposer.relay import _address, _loopback
from hccomposer.system import Clock, CommandRunner

Direction = Literal["up", "down"]
InterfaceKind = Literal["loopback", "ethernet", "thunderbolt", "wifi", "virtual", "unknown"]

DEFAULT_PORT = 47800
MAX_ECHO_BYTES = 1 << 16
MAX_TRANSFER_BYTES = 1 << 34  # total sample; each connection carries at most one bounded frame
MAX_FRAME_BYTES = 64 << 20
_HEADER = struct.Struct("!cQ")
_ACK = struct.Struct("!Q")
_CHUNK = 1 << 22


@dataclass(frozen=True)
class InterfaceInfo:
    name: str
    kind: InterfaceKind
    driver: str | None
    negotiated_mbps: int | None


@dataclass(frozen=True)
class LinkMeasurement:
    peer: str
    rtt_min_us: float
    rtt_p50_us: float
    rtt_p99_us: float
    up_Bps: float
    up_streams: int
    down_Bps: float
    down_streams: int
    interface: InterfaceInfo | None
    link_class: str
    measured_at: str

    @property
    def negotiated_utilization(self) -> float | None:
        if self.interface is None or not self.interface.negotiated_mbps:
            return None
        return max(self.up_Bps, self.down_Bps) * 8 / (self.interface.negotiated_mbps * 1e6)


class Peer(Protocol):
    def round_trip(self, size: int) -> None: ...
    def transfer(self, direction: Direction, streams: int, nbytes: int) -> None: ...


def _recv_exact(sock: socket.socket, view: memoryview) -> None:
    while view:
        n = sock.recv_into(view)
        if n == 0:
            raise ConnectionError("peer closed the connection")
        view = view[n:]


def _drain(sock: socket.socket, nbytes: int, buf: bytearray) -> None:
    view = memoryview(buf)
    while nbytes:
        _recv_exact(sock, view[: min(nbytes, len(buf))])
        nbytes -= min(nbytes, len(buf))


def _fill(sock: socket.socket, nbytes: int, payload: bytes) -> None:
    view = memoryview(payload)
    while nbytes:
        sock.sendall(view[: min(nbytes, len(payload))])
        nbytes -= min(nbytes, len(payload))


class _ProbeHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        sock: socket.socket = self.request
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        header = bytearray(_HEADER.size)
        try:
            _recv_exact(sock, memoryview(header))
            op, arg = _HEADER.unpack(header)
            if op == b"P" and 0 < arg <= MAX_ECHO_BYTES:
                message = bytearray(arg)
                while True:
                    _recv_exact(sock, memoryview(message))
                    sock.sendall(message)
            elif op == b"U" and arg <= MAX_FRAME_BYTES:
                _drain(sock, arg, bytearray(_CHUNK))
                sock.sendall(_ACK.pack(arg))
            elif op == b"D" and arg <= MAX_FRAME_BYTES:
                _fill(sock, arg, cast(ProbeServer, self.server).payload)
        except (ConnectionError, TimeoutError):
            return


class ProbeServer(BoundedThreads, socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, bind: str, port: int, idle_timeout_s: float = 30.0, *, allow=()):
        self.peers = {_address(peer) for peer in allow}
        if not self.peers and not _loopback(bind):
            raise ValueError("non-local bind requires --allow PEER_IP")
        super().__init__((bind, port), _ProbeHandler)
        self.idle_timeout_s = idle_timeout_s
        self.payload = os.urandom(_CHUNK)

    def verify_request(self, request, client_address):
        peer = _address(client_address[0])
        return peer.is_loopback or peer in self.peers

    def get_request(self):
        sock, addr = super().get_request()
        sock.settimeout(self.idle_timeout_s)
        return sock, addr


def serve(bind: str, port: int, lifetime_s: float, *, allow=()) -> None:
    with ProbeServer(bind, port, allow=allow) as server:
        stopper = threading.Timer(lifetime_s, server.shutdown)
        stopper.daemon = True
        stopper.start()
        server.serve_forever()
        stopper.cancel()


class TcpPeer:
    def __init__(self, host: str, port: int, timeout_s: float = 30.0):
        self.address = (host, port)
        self.timeout_s = timeout_s
        self._payload = os.urandom(_CHUNK)
        self._echo: socket.socket | None = None
        self._echo_buf = bytearray()

    def _connect(self, op: bytes, arg: int) -> socket.socket:
        sock = socket.create_connection(self.address, timeout=self.timeout_s)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.sendall(_HEADER.pack(op, arg))
        return sock

    def __enter__(self) -> TcpPeer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def round_trip(self, size: int) -> None:
        if self._echo is None or len(self._echo_buf) != size:
            self.close()
            self._echo, self._echo_buf = self._connect(b"P", size), bytearray(size)
        self._echo.sendall(self._payload[:size])
        _recv_exact(self._echo, memoryview(self._echo_buf))

    def transfer(self, direction: Direction, streams: int, nbytes: int) -> None:
        def frame(nbytes: int) -> None:
            with self._connect(b"U" if direction == "up" else b"D", nbytes) as sock:
                if direction == "up":
                    _fill(sock, nbytes, self._payload)
                    ack = bytearray(_ACK.size)
                    _recv_exact(sock, memoryview(ack))
                    if _ACK.unpack(ack)[0] != nbytes:
                        raise ConnectionError("peer acknowledged a different byte count")
                else:
                    _drain(sock, nbytes, bytearray(_CHUNK))
                    if sock.recv(1):
                        raise ConnectionError("peer sent more bytes than requested")

        def one(_: int) -> None:
            for offset in range(0, nbytes, MAX_FRAME_BYTES):
                frame(min(nbytes - offset, MAX_FRAME_BYTES))

        with ThreadPoolExecutor(streams) as pool:
            list(pool.map(one, range(streams)))

    def close(self) -> None:
        if self._echo is not None:
            self._echo.close()
            self._echo = None


@dataclass(frozen=True)
class RttStats:
    min_us: float
    p50_us: float
    p99_us: float


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    return sorted_values[max(0, math.ceil(pct / 100 * len(sorted_values)) - 1)]


def measure_rtt(peer: Peer, clock: Clock, *, samples: int = 200, warmup: int = 10, size: int = 64) -> RttStats:
    for _ in range(warmup):
        peer.round_trip(size)
    rtts = []
    for _ in range(samples):
        start = clock()
        peer.round_trip(size)
        rtts.append((clock() - start) * 1e6)
    rtts.sort()
    return RttStats(rtts[0], _percentile(rtts, 50), _percentile(rtts, 99))


def measure_goodput(
    peer: Peer,
    clock: Clock,
    direction: Direction,
    *,
    target_s: float = 0.5,
    stream_counts: Sequence[int] = (1, 2, 4, 8),
    start_bytes: int = 1 << 22,
    min_gain: float = 1.10,
) -> tuple[float, int]:
    """Return (bytes/s, streams): more streams are tried while each adds at least `min_gain`."""
    best_Bps, best_streams = 0.0, 0
    for streams in stream_counts:
        nbytes = start_bytes
        while True:
            start = clock()
            peer.transfer(direction, streams, nbytes)
            elapsed = clock() - start
            if elapsed >= target_s or nbytes >= MAX_TRANSFER_BYTES:
                break
            growth = 64.0 if elapsed <= 0 else min(64.0, target_s / elapsed * 1.1)
            nbytes = min(MAX_TRANSFER_BYTES, max(nbytes + 1, int(nbytes * growth)))
        goodput = streams * nbytes / elapsed
        if goodput < best_Bps * min_gain:
            break
        best_Bps, best_streams = goodput, streams
    return best_Bps, best_streams


_MEDIA = re.compile(r"media:[^(\n]*\((\d+(?:\.\d+)?)(G?)base", re.IGNORECASE)
_VIRTUAL_PREFIXES = ("utun", "ipsec", "gif", "stf", "awdl", "llw", "anpi", "ap")


def _route_device_linux(ip: str, run: CommandRunner) -> str:
    return json.loads(run(["ip", "-j", "route", "get", ip]))[0]["dev"]


def _interface_linux(name: str, root: Path) -> InterfaceInfo:
    net = root / "sys/class/net" / name
    if name == "lo":
        return InterfaceInfo(name, "loopback", None, None)
    device = net / "device"
    if not device.exists():
        return InterfaceInfo(name, "virtual", None, None)
    driver_link = device / "driver"
    driver = driver_link.resolve().name if driver_link.exists() else None
    if driver == "thunderbolt-net":
        return InterfaceInfo(name, "thunderbolt", driver, None)
    if (net / "wireless").exists() or (net / "phy80211").exists():
        return InterfaceInfo(name, "wifi", driver, None)
    try:
        speed = int((net / "speed").read_text().strip())
    except (OSError, ValueError):
        speed = -1
    return InterfaceInfo(name, "ethernet", driver, speed if speed > 0 else None)


def _interface_darwin(ip: str, run: CommandRunner) -> InterfaceInfo:
    route = run(["route", "-n", "get", ip])
    name = next(line.split(":", 1)[1].strip() for line in route.splitlines() if line.strip().startswith("interface:"))
    if name.startswith("lo"):
        return InterfaceInfo(name, "loopback", None, None)
    ports = dict(re.findall(r"Hardware Port: ([^\n]+)\nDevice: (\S+)", run(["networksetup", "-listallhardwareports"])))
    port = next((p for p, dev in ports.items() if dev == name), "")
    if "Thunderbolt" in port:
        return InterfaceInfo(name, "thunderbolt", None, None)
    if port == "Wi-Fi":
        return InterfaceInfo(name, "wifi", None, None)
    if not port and name.startswith(_VIRTUAL_PREFIXES):
        return InterfaceInfo(name, "virtual", None, None)
    media = _MEDIA.search(run(["ifconfig", name]))
    mbps = None
    if media:
        value, giga = float(media.group(1)), media.group(2)
        mbps = int(value * 1000) if giga else int(value)
    return InterfaceInfo(name, "ethernet", None, mbps)


def route_interface(ip: str, *, system: str, run: CommandRunner, root: Path = Path("/")) -> InterfaceInfo | None:
    try:
        if system == "linux":
            return _interface_linux(_route_device_linux(ip, run), root)
        if system == "darwin":
            return _interface_darwin(ip, run)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, StopIteration):
        return None
    return None


def link_class(interface: InterfaceInfo | None) -> str:
    if interface is None:
        return "unknown"
    match interface.kind:
        case "loopback":
            return "same-host"
        case "thunderbolt":
            return "Thunderbolt"
        case "wifi":
            return "Wi-Fi"
        case "virtual":
            return "virtual"
        case "ethernet" if interface.negotiated_mbps:
            gbps = interface.negotiated_mbps / 1000
            return f"{gbps:g}GbE" if gbps >= 1 else f"{interface.negotiated_mbps}Mb/s Ethernet"
    return "unknown"


def resolve_ip(host: str, port: int) -> str:
    return str(socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)[0][4][0])


def probe_link(
    peer: Peer,
    label: str,
    interface: InterfaceInfo | None,
    *,
    clock: Clock,
    measured_at: str,
    target_s: float = 0.5,
) -> LinkMeasurement:
    rtt = measure_rtt(peer, clock)
    up_Bps, up_streams = measure_goodput(peer, clock, "up", target_s=target_s)
    down_Bps, down_streams = measure_goodput(peer, clock, "down", target_s=target_s)
    return LinkMeasurement(
        peer=label,
        rtt_min_us=rtt.min_us,
        rtt_p50_us=rtt.p50_us,
        rtt_p99_us=rtt.p99_us,
        up_Bps=up_Bps,
        up_streams=up_streams,
        down_Bps=down_Bps,
        down_streams=down_streams,
        interface=interface,
        link_class=link_class(interface),
        measured_at=measured_at,
    )
