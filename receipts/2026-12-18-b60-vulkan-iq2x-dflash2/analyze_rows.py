#!/usr/bin/env python3
"""Summarize rows.jsonl from vk_dflash2_abba.py: speed, draft acceptance, and token-id parity.

Usage: analyze_rows.py rows.jsonl
Parity pairs: plain leg vs plain leg (engine determinism), spec leg vs spec leg, and every spec
request against the plain leg that ran at the same ABBA position class. Divergence is reported as
the index of the first differing token id.
"""
import json
import statistics as st
import sys
from collections import defaultdict

rows = [json.loads(line) for line in open(sys.argv[1])]
by = defaultdict(dict)  # name -> leg -> row
for r in rows:
    by[r["name"]][r["leg"]] = r
legs = sorted({r["leg"] for r in rows})
arm_of = {r["leg"]: r["arm"] for r in rows}
print("legs:", {leg: arm_of[leg] for leg in legs})


def pooled(arm):
    toks = sum(r["n"] or 0 for r in rows if r["arm"] == arm and r["n"] and r["tok_s"])
    secs = sum((r["n"] or 0) / r["tok_s"] for r in rows if r["arm"] == arm and r["n"] and r["tok_s"])
    return toks / secs if secs else 0.0


for arm in ("plain", "spec"):
    xs = [r["tok_s"] for r in rows if r["arm"] == arm and r["tok_s"] and (r["n"] or 0) > 8]
    print(f"{arm}: median {st.median(xs):.3f} tok/s, pooled {pooled(arm):.3f} tok/s, requests {len(xs)}")
sp = [r for r in rows if r["arm"] == "spec" and r["draft_n"]]
print(f"draft: offered {sum(r['draft_n'] for r in sp)} accepted {sum(r['draft_acc'] or 0 for r in sp)} "
      f"({100 * sum(r['draft_acc'] or 0 for r in sp) / sum(r['draft_n'] for r in sp):.1f}%)")
print(f"spec over plain (pooled): {pooled('spec') / pooled('plain'):.4f}x")


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare(la, lb, label):
    same = tot = 0
    bad = []
    for name, d in sorted(by.items()):
        if la in d and lb in d and d[la]["ids"] and d[lb]["ids"]:
            tot += 1
            i = first_diff(d[la]["ids"], d[lb]["ids"])
            if i is None:
                same += 1
            else:
                bad.append((name, i, len(d[la]["ids"]), len(d[lb]["ids"])))
    print(f"{label}: {same}/{tot} identical" + ("" if not bad else "; differ: " + ", ".join(
        f"{n}@{i} (len {a} vs {b})" for n, i, a, b in bad)))


plain = [leg for leg in legs if arm_of[leg] == "plain"]
spec = [leg for leg in legs if arm_of[leg] == "spec"]
if len(plain) >= 2:
    compare(plain[0], plain[1], f"plain leg{plain[0]} vs plain leg{plain[1]}")
if len(spec) >= 2:
    compare(spec[0], spec[1], f"spec leg{spec[0]} vs spec leg{spec[1]}")
for p in plain:
    for s in spec:
        compare(p, s, f"plain leg{p} vs spec leg{s}")
