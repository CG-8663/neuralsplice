#!/usr/bin/env python3
"""Mean PCIe receive/transmit rate over each decode window of the two PCIe-probe legs.

P leg: plain decode only. T leg: plain decode then tree-16 decode, same process.
A window is [line time - duration, line time]; the engine prints its summary line right after the phase, and `ts` stamps the line when it arrives
(1 s resolution). dmon samples once a second and occasionally skips a second, so the mean is over the samples present. Rates are MB/s as dmon reports them.
"""
import re
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
STAMP = re.compile(r"^(\d\d):(\d\d):(\d\d) ")


def secs(h, m, s):
    return int(h) * 3600 + int(m) * 60 + int(s)


def dmon(path):
    rows = []
    for line in path.read_text().splitlines():
        f = line.split()
        if len(f) == 4 and re.fullmatch(r"\d\d:\d\d:\d\d", f[0]):
            h, m, s = f[0].split(":")
            rows.append((secs(h, m, s), int(f[2]), int(f[3])))
    return rows


def windows(path):
    out = []
    for line in path.read_text().splitlines():
        m = STAMP.match(line)
        if not m:
            continue
        t_end = secs(*m.groups())
        p = re.search(r"plain decode (\d+) tokens ([\d.]+) s", line)
        d = re.search(r"dflash2 N=16: (\d+) tokens, (\d+) rounds .* decode ([\d.]+) s", line)
        if p:
            out.append(("plain", t_end, float(p.group(2)), int(p.group(1)), None))
        if d:
            out.append(("tree16", t_end, float(d.group(3)), int(d.group(1)), int(d.group(2))))
    return out


for leg in ("P", "T"):
    rows = dmon(root / f"dmon-{leg}.txt")
    for name, t_end, dur, toks, rounds in windows(root / f"{leg}.log"):
        t0 = t_end - round(dur)
        inside = [r for r in rows if t0 < r[0] <= t_end]
        if not inside:
            continue
        rx = sum(r[1] for r in inside) / len(inside)
        tx = sum(r[2] for r in inside) / len(inside)
        peak = max(r[1] for r in inside)
        gb = rx * dur / 1000.0
        extra = f" per_round={gb / rounds * 1000:.0f} MB" if rounds else f" per_token={gb / toks * 1000:.0f} MB"
        print(f"leg {leg} {name:6s} {dur:6.2f} s, {len(inside):2d} samples: rx mean {rx:7.0f} MB/s peak {peak:6d} MB/s, tx mean {tx:6.0f} MB/s; "
              f"~{gb:5.0f} GB received;{extra}")
