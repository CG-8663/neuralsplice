"""Real SHM mailbox microbench: forked producer/consumer over the ABI.

Prints measured one-way + RTT latency. The contract (<15 us one-way) is asserted
at a smoke bound of 200 us here so a loaded CI host can't flake the suite;
the printed medians are the receipt — run `layersplice_plan bench` on the target
for the binding number (env LAYERSPLICE_BENCH_MAX_US tightens this assert).
"""

import os

import pytest

from layersplice.bench import run_bench

MAX_US = float(os.environ.get("LAYERSPLICE_BENCH_MAX_US", "200"))


def test_shm_handoff_latency():
    r = run_bench(f"pytest-bench-{os.getpid()}", payload_bytes=8192, reps=100, warmup=10)
    print(
        f"\nSHM mailbox: one-way median {r.median_one_way_us:.2f} us "
        f"(p90 {r.p90_one_way_us:.2f}) | rtt median {r.median_rtt_us:.2f} us | "
        f"payload {r.payload_bytes}B reps {r.reps}"
    )
    assert r.median_one_way_us < MAX_US


def test_small_decode_payload():
    r = run_bench(f"pytest-bench2-{os.getpid()}", payload_bytes=5120, reps=100, warmup=10)
    print(f"\n[1,1,2560] fp16: one-way median {r.median_one_way_us:.2f} us")
    assert r.median_one_way_us < MAX_US
