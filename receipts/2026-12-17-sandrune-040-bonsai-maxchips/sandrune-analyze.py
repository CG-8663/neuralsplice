#!/usr/bin/env python3
"""Read sandrune bench --compare-stock logs and print the ON/OFF table, ratios, noise and implied bandwidth.

Usage: sandrune-analyze.py <dir-with-bench-pairN.log> [--peak-gbs 400] [--sustained-gbs 340] [--bytes 3803452480]
"""
import argparse
import pathlib
import re

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--peak-gbs", type=float, required=True, help="chip peak DRAM bandwidth, GB/s (spec)")
ap.add_argument("--sustained-gbs", type=float, default=None, help="optional sustained figure to compare against")
ap.add_argument("--bytes", type=int, default=3803452480, help="model file size in bytes")
ap.add_argument("--label", default="")
a = ap.parse_args()

legs = []
for p in sorted(pathlib.Path(a.dir).glob("bench-pair*.log"), key=lambda q: int(re.search(r"(\d+)", q.stem).group(1))):
    cur = None
    for line in p.read_text().splitlines():
        if line.startswith("--- SANDRUNE ON"):
            cur = {"pair": p.stem, "arm": "ON"}; legs.append(cur)
        elif line.startswith("--- SANDRUNE KERNELS OFF"):
            cur = {"pair": p.stem, "arm": "OFF"}; legs.append(cur)
        elif cur is not None:
            m = re.search(r"\|\s+(pp16|pp512|tg64)\s+\|\s+([0-9.]+)\s*±\s*([0-9.]+)", line)
            if m:
                cur[m.group(1)] = (float(m.group(2)), float(m.group(3)))
if not legs:
    raise SystemExit(f"no bench rows found in {a.dir}")
GB = a.bytes / 1e9
print(f"{a.label} legs={len(legs)} model={GB:.3f} GB  peak={a.peak_gbs:.0f} GB/s")
print(f"{'leg':14} {'arm':3} {'pp16':>14} {'pp512':>14} {'tg64':>14} {'tg64 GB/s':>10} {'% peak':>7}" + ("  %sust" if a.sustained_gbs else ""))
for L in legs:
    tg = L["tg64"][0]; bws = tg * GB
    extra = f"  {bws / a.sustained_gbs * 100:5.1f}%" if a.sustained_gbs else ""
    print(f"{L['pair']:14} {L['arm']:3} {L['pp16'][0]:8.2f}±{L['pp16'][1]:<4.2f} {L['pp512'][0]:8.2f}±{L['pp512'][1]:<4.2f} {tg:8.2f}±{L['tg64'][1]:<4.2f} {bws:10.1f} {bws / a.peak_gbs * 100:6.1f}%{extra}")

on = [L for L in legs if L["arm"] == "ON"]; off = [L for L in legs if L["arm"] == "OFF"]
r = lambda k: sum(x[k][0] for x in on) / len(on) / (sum(x[k][0] for x in off) / len(off))
spread = lambda xs, k: (max(x[k][0] for x in xs) / min(x[k][0] for x in xs) - 1) * 100
print()
print(f"ON/OFF mean ratio: tg64 {r('tg64'):.3f}x   pp512 {r('pp512'):.3f}x   pp16 {r('pp16'):.3f}x")
print(f"run-to-run spread: ON tg64 {spread(on, 'tg64'):.2f}%  OFF tg64 {spread(off, 'tg64'):.2f}%  ON pp512 {spread(on, 'pp512'):.2f}%  OFF pp512 {spread(off, 'pp512'):.2f}%")
m = lambda xs, k: sum(x[k][0] for x in xs) / len(xs)
print(f"MEAN ON tg64 {m(on, 'tg64'):.2f}  OFF tg64 {m(off, 'tg64'):.2f}  ON pp512 {m(on, 'pp512'):.2f}  OFF pp512 {m(off, 'pp512'):.2f}")
