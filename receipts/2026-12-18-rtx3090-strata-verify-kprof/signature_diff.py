import collections
from pathlib import Path
import json
import re
import sys

D = str(Path(__file__).resolve().parent) + "/"
GEN = 192
NPROMPT = 3


def load(leg):
    raw = open(f"{D}kprof-{leg}.json", "rb").read().decode("utf-8", "replace")
    raw = re.sub(r'"name":"(?:[^"\\]|\\.)*?","n"', '"name":"x","n"', raw)  # names are not usable here
    d = json.loads(raw)
    by = collections.defaultdict(lambda: [0, 0])  # signature -> [count, ns]
    for k in d["kernels"]:
        sig = (k["reg"], tuple(k["block"]), k["smem"])
        by[sig][0] += k["n"]
        by[sig][1] += k["ns"]
    return by, d["total_kernels"], d["total_kernel_ns"]


P, pn, pt = load("P")
print(f"P: {pn} kernels, {pt/1e6:.0f} ms kernel time, {len(P)} launch signatures")
rows_by_k = {1: 2, 2: 3}
res = {}
for leg, K in (("M1", 1), ("M2", 2)):
    M, mn, mt = load(leg)
    rounds = {1: 100 + 109 + 110, 2: 76 + 83 + 91}[K]
    tokens = GEN * NPROMPT
    print(f"\n{leg} (K={K}): {mn} kernels, {mt/1e6:.0f} ms kernel time; speculative phase = M minus P: {(mn-pn)} kernels, {(mt-pt)/1e6:.0f} ms over {rounds} rounds "
          f"-> {(mt-pt)/1e6/rounds:.2f} ms GPU kernel time and {(mn-pn)/rounds:.0f} kernels per round ({rows_by_k[K]} rows)")
    diff = {}
    for sig in set(P) | set(M):
        c0, t0 = P.get(sig, (0, 0))
        c1, t1 = M.get(sig, (0, 0))
        diff[sig] = (c1 - c0, t1 - t0)
    res[K] = (diff, rounds)
DOM = (32, (256, 1, 1), 0)  # the signature that dominates the speculative phase (names are not available; role is inferred)
print(f"\ndominant signature {DOM}: plain decode (1 row) {P[DOM][1]/1e6/(GEN*NPROMPT):.2f} ms and {P[DOM][0]/(GEN*NPROMPT):.1f} launches per token "
      f"({P[DOM][1]/P[DOM][0]/1e3:.1f} us/launch; the plain process also holds 3 prefills and the model load, so this is an upper bound)")
for K in (1, 2):
    diff, rounds = res[K]
    print(f"\nK={K}: spec-phase kernel time per round by launch signature (reg, block, smem): ms/round, launches/round")
    for sig, (c, t) in sorted(diff.items(), key=lambda kv: -kv[1][1])[:10]:
        print(f"  {str(sig):32s} {t/1e6/rounds:7.2f} ms  {c/rounds:7.1f} launches")
d1, r1 = res[1]
d2, r2 = res[2]
print("\nper-signature K=2 minus K=1 (one extra verify row, ms per round and launches per round):")
rows = []
for sig in set(d1) | set(d2):
    t1 = d1.get(sig, (0, 0))[1] / r1
    t2 = d2.get(sig, (0, 0))[1] / r2
    c1 = d1.get(sig, (0, 0))[0] / r1
    c2 = d2.get(sig, (0, 0))[0] / r2
    rows.append((t2 - t1, sig, c2 - c1, t1, t2))
for dt, sig, dc, t1, t2 in sorted(rows, reverse=True)[:10]:
    print(f"  {str(sig):32s} +{dt/1e6:6.2f} ms   {dc:+7.1f} launches   (K=1 {t1/1e6:.2f} -> K=2 {t2/1e6:.2f} ms/round)")
tot1 = sum(t for _, t in d1.values()) / r1 / 1e6
tot2 = sum(t for _, t in d2.values()) / r2 / 1e6
print(f"\ntotal spec-phase GPU kernel time per round: K=1 {tot1:.2f} ms, K=2 {tot2:.2f} ms; one extra row = {tot2-tot1:.2f} ms")
