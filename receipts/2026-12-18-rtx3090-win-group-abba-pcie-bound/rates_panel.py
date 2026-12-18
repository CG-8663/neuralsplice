#!/usr/bin/env python3
"""Pooled PCIe receive rate over all plain-decode and tree-16-decode windows of one multi-prompt leg (log stamped by ts, dmon at 1 s)."""
import re
import sys
from pathlib import Path

d = Path(sys.argv[1])
for tag in sys.argv[2:]:
    rows = {}
    for line in (d / f"dmon-{tag}.txt").read_text().splitlines():
        f = line.split()
        if len(f) == 4 and re.fullmatch(r"\d\d:\d\d:\d\d", f[0]):
            h, m, s = map(int, f[0].split(":"))
            rows[h * 3600 + m * 60 + s] = int(f[2])
    acc = {"plain": [0.0, 0.0, 0], "tree16": [0.0, 0.0, 0]}   # MB received, seconds, tokens/rounds
    for line in (d / f"{tag}.log").read_text().splitlines():
        m = re.match(r"(\d\d):(\d\d):(\d\d) ", line)
        if not m:
            continue
        t_end = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
        p = re.search(r"plain decode (\d+) tokens ([\d.]+) s", line)
        q = re.search(r"dflash2 N=16: (\d+) tokens, (\d+) rounds .* decode ([\d.]+) s", line)
        if p:
            kind, dur, n = "plain", float(p[2]), int(p[1])
        elif q:
            kind, dur, n = "tree16", float(q[3]), int(q[2])
        else:
            continue
        t0 = t_end - round(dur)
        vals = [v for t, v in rows.items() if t0 < t <= t_end]
        if vals:
            acc[kind][0] += sum(vals) / len(vals) * dur
            acc[kind][1] += dur
            acc[kind][2] += n
    for kind, (mb, sec, n) in acc.items():
        if sec:
            unit = "token" if kind == "plain" else "round"
            print(f"{tag} {kind:6s}: {sec:6.1f} s pooled, mean rx {mb / sec:7.0f} MB/s, {mb / n:6.0f} MB per {unit} ({n} {unit}s)")
