"""SHM mailbox latency microbench: real producer/consumer processes over the ABI.

Measures produce->consume-visible latency (t1 - t0 across the futex wake) and
round-trip time over a second channel. CLOCK_MONOTONIC is shared across processes,
so cross-process deltas are valid.
"""

from __future__ import annotations

import os
import statistics
import struct
import time
from dataclasses import dataclass

from .mailbox import ChannelReader, ChannelWriter, destroy

# leading 8 bytes of every bench payload: producer's CLOCK_MONOTONIC ns at send
_TS = struct.Struct("<Q")


@dataclass(frozen=True)
class BenchResult:
    reps: int
    payload_bytes: int
    one_way_ns: list[float]
    rtt_ns: list[float]

    @property
    def median_one_way_us(self) -> float:
        return statistics.median(self.one_way_ns) / 1e3

    @property
    def median_rtt_us(self) -> float:
        return statistics.median(self.rtt_ns) / 1e3

    @property
    def p90_one_way_us(self) -> float:
        s = sorted(self.one_way_ns)
        return s[min(len(s) - 1, int(len(s) * 0.9))] / 1e3


def _consumer(session: str, reps: int, ready_fd: int, payload_bytes: int) -> None:
    rd = ChannelReader.open(session, "a2b")
    wr = ChannelWriter.create(session, "b2a", (1, 1, payload_bytes // 4), "fp32")
    os.write(ready_fd, b"R")
    tail = bytes(payload_bytes - _TS.size)
    for _ in range(reps):
        payload, end = rd.peek()
        t1 = time.monotonic_ns()
        rd.ack()
        del payload
        wr.send(_TS.pack(t1) + tail)
        if end:
            break
    rd._v.close()
    wr._v.close()
    os._exit(0)


def run_bench(
    session: str,
    payload_bytes: int = 8192,
    reps: int = 200,
    warmup: int = 10,
) -> BenchResult:
    """Fork a real consumer process; measure one-way and RTT handoff latency."""
    destroy(session)  # clean slate
    wr = ChannelWriter.create(session, "a2b", (1, 1, payload_bytes // 4), "fp32")
    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        _consumer(session, reps + warmup, w_fd, payload_bytes)
    os.close(w_fd)
    os.read(r_fd, 1)  # consumer channels ready
    os.close(r_fd)
    rd = ChannelReader.open(session, "b2a")

    one_way: list[float] = []
    rtt: list[float] = []
    buf = bytes(payload_bytes)
    for i in range(reps + warmup):
        t0 = time.monotonic_ns()
        wr.send(_TS.pack(t0) + buf[_TS.size :])
        echo, _ = rd.peek()
        t2 = time.monotonic_ns()
        t1 = _TS.unpack(echo[: _TS.size])[0]
        rd.ack()
        del echo
        if i < warmup:
            continue
        one_way.append(t1 - t0)
        rtt.append(t2 - t0)
    wr.finish()
    os.waitpid(pid, 0)
    rd._v.close()
    wr._v.close()
    destroy(session)
    return BenchResult(reps, payload_bytes, one_way, rtt)


def measure_switch_latency(session: str, pairs: list[tuple[str, str]], reps: int = 50) -> dict:
    """T(e2 -> e): mailbox handoff cost per ordered engine pair. Each pair gets a
    fresh channel so the number includes channel setup only once (first rep warmup).
    Returns {(e2, e): median_us}."""
    out = {}
    for e2, e in pairs:
        sess = f"{session}-sw-{e2}-{e}"
        r = run_bench(sess, payload_bytes=8192, reps=reps, warmup=5)
        out[(e2, e)] = r.median_one_way_us
    return out
