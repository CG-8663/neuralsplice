import subprocess
import threading
from pathlib import Path

import pytest

from hccomposer.linkprobe import (
    MAX_ECHO_BYTES,
    InterfaceInfo,
    ProbeServer,
    TcpPeer,
    link_class,
    measure_goodput,
    measure_rtt,
    probe_link,
    route_interface,
)


class VirtualClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class SimulatedLink:
    def __init__(self, clock: VirtualClock, *, rtt_s: float, link_Bps: float, per_stream_Bps: float, rtts=None):
        self.clock = clock
        self.rtt_s = rtt_s
        self.link_Bps = link_Bps
        self.per_stream_Bps = per_stream_Bps
        self.rtts = list(rtts or [])
        self.transfers: list[tuple[str, int, int, float]] = []

    def round_trip(self, size: int) -> None:
        self.clock.t += (self.rtts.pop(0) if self.rtts else self.rtt_s) + 2 * size / self.link_Bps

    def transfer(self, direction, streams, nbytes):
        elapsed = self.rtt_s + streams * nbytes / min(self.link_Bps, streams * self.per_stream_Bps)
        self.clock.t += elapsed
        self.transfers.append((direction, streams, nbytes, elapsed))


def test_rtt_percentiles_use_nearest_rank():
    clock = VirtualClock()
    link = SimulatedLink(
        clock, rtt_s=0, link_Bps=1e30, per_stream_Bps=1e30, rtts=[i * 1e-6 for i in [5] * 10 + list(range(100, 0, -1))]
    )
    stats = measure_rtt(link, clock, samples=100, warmup=10)
    assert (round(stats.min_us), round(stats.p50_us), round(stats.p99_us)) == (1, 50, 99)


def test_rtt_includes_serialization_of_the_ping():
    clock = VirtualClock()
    link = SimulatedLink(clock, rtt_s=100e-6, link_Bps=125e6, per_stream_Bps=125e6)
    stats = measure_rtt(link, clock, samples=20, warmup=0, size=64)
    assert stats.min_us == pytest.approx(100 + 2 * 64 / 125e6 * 1e6)
    assert stats.p99_us == pytest.approx(stats.min_us)


def test_goodput_adds_streams_until_the_link_saturates():
    clock = VirtualClock()
    link = SimulatedLink(clock, rtt_s=50e-6, link_Bps=12.5e9, per_stream_Bps=3e9)
    goodput, streams = measure_goodput(link, clock, "up", target_s=0.5)
    assert streams == 4
    assert goodput == pytest.approx(12e9, rel=0.01)
    assert {s for _, s, _, _ in link.transfers} == {1, 2, 4, 8}


def test_goodput_keeps_one_stream_when_a_second_adds_nothing():
    clock = VirtualClock()
    link = SimulatedLink(clock, rtt_s=200e-6, link_Bps=117.5e6, per_stream_Bps=1e12)
    goodput, streams = measure_goodput(link, clock, "down", target_s=0.5)
    assert streams == 1
    assert goodput == pytest.approx(117.5e6, rel=0.01)
    assert {s for _, s, _, _ in link.transfers} == {1, 2}


def test_each_reported_transfer_ran_for_at_least_the_target_duration():
    clock = VirtualClock()
    link = SimulatedLink(clock, rtt_s=100e-6, link_Bps=1.25e9, per_stream_Bps=1.25e9)
    measure_goodput(link, clock, "up", target_s=0.25)
    last_per_count = {streams: elapsed for _, streams, _, elapsed in link.transfers}
    assert all(elapsed >= 0.25 for elapsed in last_per_count.values())


def test_probe_link_reports_both_directions_and_the_interface_class():
    clock = VirtualClock()
    link = SimulatedLink(clock, rtt_s=80e-6, link_Bps=3e9, per_stream_Bps=3e9)
    nic = InterfaceInfo("en24", "ethernet", None, 100_000)
    m = probe_link(link, "192.0.2.2:47800", nic, clock=clock, measured_at="2026-12-07T00:00:00+00:00")
    assert m.link_class == "100GbE"
    assert m.rtt_p50_us == pytest.approx(80 + 2 * 64 / 3e9 * 1e6)
    assert m.up_Bps == pytest.approx(3e9, rel=0.01) and m.down_Bps == pytest.approx(3e9, rel=0.01)
    assert (m.up_streams, m.down_streams) == (1, 1)
    assert m.negotiated_utilization == pytest.approx(0.24, rel=0.01)


@pytest.mark.parametrize(
    "interface, expected",
    [
        (InterfaceInfo("lo", "loopback", None, None), "same-host"),
        (InterfaceInfo("thunderbolt0", "thunderbolt", "thunderbolt-net", None), "Thunderbolt"),
        (InterfaceInfo("wlan0", "wifi", "iwlwifi", None), "Wi-Fi"),
        (InterfaceInfo("eth0", "virtual", None, None), "virtual"),
        (InterfaceInfo("e", "ethernet", "mlx5_core", 100_000), "100GbE"),
        (InterfaceInfo("e", "ethernet", "mlx5_core", 25_000), "25GbE"),
        (InterfaceInfo("e", "ethernet", "ixgbe", 10_000), "10GbE"),
        (InterfaceInfo("e", "ethernet", "r8169", 2_500), "2.5GbE"),
        (InterfaceInfo("e", "ethernet", "igb", 1_000), "1GbE"),
        (InterfaceInfo("e", "ethernet", "e100", 100), "100Mb/s Ethernet"),
        (InterfaceInfo("e", "ethernet", "igb", None), "unknown"),
        (None, "unknown"),
    ],
)
def test_link_class_comes_from_interface_facts(interface, expected):
    assert link_class(interface) == expected


def _netdev(root: Path, name: str, *, driver: str | None = None, speed: str | None = None, wireless=False) -> None:
    net = root / "sys/class/net" / name
    net.mkdir(parents=True)
    if driver:
        device = root / "sys/devices/pci0000:00" / f"dev-{name}"
        drivers = root / "sys/bus/pci/drivers" / driver
        device.mkdir(parents=True)
        drivers.mkdir(parents=True, exist_ok=True)
        (device / "driver").symlink_to(drivers)
        (net / "device").symlink_to(device)
    if speed is not None:
        (net / "speed").write_text(speed + "\n")
    if wireless:
        (net / "wireless").mkdir()


def _route_runner(dev: str):
    def run(argv):
        assert argv[:4] == ["ip", "-j", "route", "get"]
        return f'[{{"dst":"{argv[4]}","dev":"{dev}","flags":[],"uid":1000,"cache":[]}}]'

    return run


@pytest.mark.parametrize(
    "dev, setup, expected",
    [
        (
            "enp1s0f0np0",
            dict(driver="mlx5_core", speed="100000"),
            InterfaceInfo("enp1s0f0np0", "ethernet", "mlx5_core", 100_000),
        ),
        ("enp2s0", dict(driver="r8169", speed="-1"), InterfaceInfo("enp2s0", "ethernet", "r8169", None)),
        (
            "thunderbolt0",
            dict(driver="thunderbolt-net"),
            InterfaceInfo("thunderbolt0", "thunderbolt", "thunderbolt-net", None),
        ),
        ("wlan0", dict(driver="iwlwifi", wireless=True), InterfaceInfo("wlan0", "wifi", "iwlwifi", None)),
        ("eth0", dict(speed="10000"), InterfaceInfo("eth0", "virtual", None, None)),
        ("lo", dict(), InterfaceInfo("lo", "loopback", None, None)),
    ],
)
def test_linux_route_interface(tmp_path, dev, setup, expected):
    _netdev(tmp_path, dev, **setup)
    assert route_interface("192.0.2.1", system="linux", run=_route_runner(dev), root=tmp_path) == expected


_PORTS = """\
Hardware Port: Ethernet Adapter (en24)
Device: en24
Ethernet Address: 0c:42:a1:00:00:00

Hardware Port: Wi-Fi
Device: en0
Ethernet Address: 00:00:00:00:00:01

Hardware Port: Thunderbolt Bridge
Device: bridge0
Ethernet Address: N/A
"""


def _darwin_runner(dev: str, media: str = ""):
    outputs = {
        ("route", "-n", "get"): f"   route to: 192.0.2.2\n  interface: {dev}\n      flags: <UP,DONE>\n",
        ("networksetup", "-listallhardwareports"): _PORTS,
        ("ifconfig",): f"{dev}: flags=8863<UP>\n\tmedia: {media}\n\tstatus: active\n",
    }

    def run(argv):
        for prefix, out in outputs.items():
            if tuple(argv[: len(prefix)]) == prefix:
                return out
        raise FileNotFoundError(argv[0])

    return run


@pytest.mark.parametrize(
    "dev, media, expected",
    [
        ("en24", "autoselect (100GBASE-CR4 <full-duplex>)", InterfaceInfo("en24", "ethernet", None, 100_000)),
        ("en24", "autoselect (10GbaseT <full-duplex>)", InterfaceInfo("en24", "ethernet", None, 10_000)),
        ("en24", "autoselect (2500Base-T <full-duplex>)", InterfaceInfo("en24", "ethernet", None, 2_500)),
        ("en24", "autoselect (1000baseT <full-duplex,flow-control>)", InterfaceInfo("en24", "ethernet", None, 1_000)),
        ("en24", "autoselect", InterfaceInfo("en24", "ethernet", None, None)),
        ("bridge0", "", InterfaceInfo("bridge0", "thunderbolt", None, None)),
        ("en0", "", InterfaceInfo("en0", "wifi", None, None)),
        ("utun3", "", InterfaceInfo("utun3", "virtual", None, None)),
        ("lo0", "", InterfaceInfo("lo0", "loopback", None, None)),
    ],
)
def test_darwin_route_interface(dev, media, expected):
    assert route_interface("192.0.2.2", system="darwin", run=_darwin_runner(dev, media)) == expected


def test_route_interface_is_none_when_the_route_lookup_fails():
    def failing(argv):
        raise subprocess.CalledProcessError(2, argv)

    assert route_interface("192.0.2.1", system="linux", run=failing) is None
    assert route_interface("192.0.2.1", system="sunos", run=failing) is None


@pytest.fixture
def loopback_server():
    server = ProbeServer("127.0.0.1", 0, idle_timeout_s=5)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def test_wire_protocol_echoes_and_moves_exact_byte_counts(loopback_server):
    with TcpPeer("127.0.0.1", loopback_server, timeout_s=5) as peer:
        for _ in range(3):
            peer.round_trip(64)
        peer.round_trip(4096)
        peer.transfer("up", 3, (1 << 20) + 7)
        peer.transfer("down", 2, (1 << 21) + 3)


def test_server_rejects_an_oversized_echo(loopback_server):
    with TcpPeer("127.0.0.1", loopback_server, timeout_s=5) as peer, pytest.raises(ConnectionError):
        peer.round_trip(MAX_ECHO_BYTES + 1)


def test_probe_requires_explicit_nonlocal_peer():
    import pytest
    from hccomposer.linkprobe import ProbeServer
    with pytest.raises(ValueError, match='allow'):
        with ProbeServer('0.0.0.0', 0):
            pass
