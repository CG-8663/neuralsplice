#!/usr/bin/env python3
"""Recompute every rate and verdict in README.md from runs/*/rows.json.

Rate = emitted tokens / HTTP wall seconds, pooled over a run's calls. Every call's IDs are
compared with plain greedy decoding's IDs for the same prompt, taken from every plain leg in
any run (all plain legs of a prompt must agree). Exit 1 on any mismatch, or on a call whose
prompt no plain leg decoded.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"


def rows(name):
    return json.loads((RUNS / name / "rows.json").read_text())


def plain_reference(names):
    ref, ok = {}, True
    for name in names:
        for r in rows(name):
            if r["arm"] != "plain":
                continue
            if ref.setdefault(r["prompt"], r["ids"]) != r["ids"]:
                print(f"plain legs disagree on {r['prompt']} ({name} leg {r['leg']})")
                ok = False
    return ref, ok


def main():
    every = sorted(p.name for p in RUNS.iterdir() if (p / "rows.json").exists())
    ref, ok = plain_reference(every)
    for name in sys.argv[1:] or every:
        arms = defaultdict(lambda: {"n": 0, "s": 0.0, "exact": 0, "calls": 0,
                                    "cls": defaultdict(lambda: [0, 0.0]), "legs": defaultdict(lambda: [0, 0.0])})
        for r in rows(name):
            a = arms[r["arm"]]
            for acc in (a["cls"][r["cls"]], a["legs"][r["leg"]]):
                acc[0] += r["n"]
                acc[1] += r["wall_s"]
            a["n"] += r["n"]
            a["s"] += r["wall_s"]
            a["calls"] += 1
            a["exact"] += r["ids"] == ref.get(r["prompt"])
        print(f"== {name}")
        for arm, a in arms.items():
            legs = " ".join(f"{v[0] / v[1]:.2f}" for _, v in sorted(a["legs"].items()))
            cls = " ".join(f"{c}={v[0] / v[1]:.2f}" for c, v in sorted(a["cls"].items()))
            print(f"  {arm:15s} {a['n'] / a['s']:8.2f} tok/s  {cls}  IDs = plain {a['exact']}/{a['calls']}  legs {legs}")
            ok &= a["exact"] == a["calls"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
