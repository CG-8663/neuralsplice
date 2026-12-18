#!/usr/bin/env python3
"""Where a CUDA decode step leaves the GPU idle, from a libkprof event trace (tools/cupti_kprof.cpp, KPROF_TRACE).

Usage: kprof_gaps.py TRACE.tsv [TOKENS_PER_KERNEL_COUNT=1620]

Lines of the trace: kind (K kernel, R runtime API, C memcpy, S synchronization), start ns, end ns, name.
The trace is split at the end of the last one-time call (allocation, function attributes, graph instantiation, occupancy
queries): everything before is the first request's setup and prefill, everything after is steady decode. In the steady part every
gap between consecutive kernels is counted and attributed to the host call that overlaps it longest. The token count is estimated
from the kernel count (the second argument is the kernels one decoded token launches); pass the real one when it is known."""
import bisect
import collections
import sys

ONCE = ("cudaMalloc", "cudaFuncSetAttribute", "cudaGraphInstantiate", "cudaOccupancy", "cudaFuncGetAttributes", "cudaMemset")


def load(path):
    kernels, host = [], []
    with open(path) as fh:
        for line in fh:
            kind, s, e, name = line.rstrip("\n").split("\t", 3)
            (kernels if kind == "K" else host).append((int(s), int(e), name))
    kernels.sort()
    host.sort()
    return kernels, host


def gaps_of(kernels):
    busy, cur, gaps = 0, kernels[0][0], []
    for s, e, _ in kernels:
        if s > cur:
            gaps.append((cur, s))
            cur = s
        if e > cur:
            busy += e - cur
            cur = e
    return busy, gaps, cur - kernels[0][0]


def attribute(gaps, host):
    starts = [h[0] for h in host]
    by, count = collections.Counter(), collections.Counter()
    for a, b in gaps:
        best, ov = "none (host between calls)", 0
        for s, e, name in host[bisect.bisect_left(starts, a - 20_000_000):]:
            if s > b:
                break
            if min(e, b) - max(s, a) > ov:
                best, ov = name.split("_v")[0], min(e, b) - max(s, a)
        by[best] += b - a
        count[best] += 1
    return by, count


def main(argv):
    kernels, host = load(argv[1])
    per_token = int(argv[2]) if len(argv) > 2 else 1620
    t0 = kernels[0][0]
    once_end = max((e for _, e, n in host if n.startswith(ONCE)), default=t0)
    print(f"trace spans {(kernels[-1][1] - t0) / 1e6:.1f} ms, {len(kernels)} kernels; one-time calls end {(once_end - t0) / 1e6:.1f} ms in "
          f"(first request: setup and prefill)")
    setup_calls = collections.Counter()
    for s, e, n in host:
        if n.startswith(ONCE):
            setup_calls[n.split("_v")[0]] += e - s
    print("one-time call time: " + ", ".join(f"{n} {t / 1e6:.1f} ms" for n, t in setup_calls.most_common()))
    steady = [k for k in kernels if k[0] >= once_end]
    busy, gaps, win = gaps_of(steady)
    tokens = len(steady) / per_token
    print(f"\nsteady decode: {len(steady)} kernels ~ {tokens:.0f} tokens, window {win / 1e6:.1f} ms = {win / 1e6 / tokens:.2f} ms/token; "
          f"kernel {busy / 1e6 / tokens:.2f} ms/token ({100 * busy / win:.1f}%), idle {(win - busy) / 1e6 / tokens:.2f} ms/token "
          f"({100 * (win - busy) / win:.1f}%)")
    small = sum(b - a for a, b in gaps if b - a < 10_000)
    mid = sum(b - a for a, b in gaps if 10_000 <= b - a < 50_000)
    big = sum(b - a for a, b in gaps if b - a >= 50_000)
    print(f"idle by gap size: <10 us {small / 1e6:.1f} ms (dependent-kernel latency), 10-50 us {mid / 1e6:.1f} ms, "
          f">=50 us {big / 1e6:.1f} ms (host-bound waits)")
    wide = sorted(b - a for a, b in gaps if b - a >= 50_000)
    if wide:
        print(f"gaps >= 50 us: {len(wide)} = {len(wide) / tokens:.1f}/token, mean {sum(wide) / len(wide) / 1e3:.0f} us, "
              f"median {wide[len(wide) // 2] / 1e3:.0f} us, p90 {wide[int(len(wide) * .9)] / 1e3:.0f} us "
              f"-> {sum(wide) / 1e6 / tokens:.2f} ms/token; the other {len(gaps) - len(wide)} gaps total {(small + mid) / 1e6 / tokens:.2f} ms/token")
    sel = [h for h in host if h[0] >= steady[0][0]]
    wide_gaps = [(a, b) for a, b in gaps if b - a >= 50_000]
    by, count = attribute(wide_gaps, sel)
    total = sum(by.values()) or 1
    print("host-bound gaps (>= 50 us) by the host call overlapping the gap longest:")
    for n, g in by.most_common(6):
        print(f"  {g / 1e6:7.1f} ms {100 * g / total:5.1f}%  {count[n]:7d} gaps  {n}")
    if wide_gaps:
        a, b = sorted(wide_gaps, key=lambda g: g[1] - g[0])[len(wide_gaps) // 2]
        print(f"\nhost events during a median-length wide gap ({(b - a) / 1e3:.0f} us), offsets from its start:")
        for s, e, n in sel:
            if e >= a - 200_000 and s <= b + 50_000:
                print(f"  {(s - a) / 1e3:8.0f} us  {(e - s) / 1e3:8.0f} us  {n.split('_v')[0]}")
        print()
    launches = [e - s for s, e, n in sel if n.startswith("cudaGraphLaunch")]
    if launches:
        d = sorted(launches)
        print(f"cudaGraphLaunch: {len(d)} calls = {len(d) / tokens:.1f}/token, host time {sum(d) / 1e6:.1f} ms = {sum(d) / 1e6 / tokens:.2f} ms/token, "
              f"median {d[len(d) // 2] / 1e3:.0f} us, p90 {d[int(len(d) * .9)] / 1e3:.0f} us")


if __name__ == "__main__":
    main(sys.argv)
