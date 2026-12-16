#!/usr/bin/env python3
"""Recompute every rate and verdict in README.md from runs/*/rows.json.

Rate = emitted tokens / HTTP wall seconds, pooled over a run's calls. Every call's IDs are
compared with the plain greedy IDs of the same prompt (from the run itself, or from the
paired run on the same panel when a run had no plain arm). Exit 1 on any mismatch.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"
# Runs without a plain arm take their reference from a run on the same panel.
REFERENCE = {"check2-serve-defaults": "check2-eval3", "check1-serve-defaults": "check1-eval3",
             "dev6-serve-defaults": "run3-eval3", "dev5-restart": "run2-eval2"}


def rows(name):
    return json.loads((RUNS / name / "rows.json").read_text())


def plain_ids(name):
    return {r["prompt"]: r["ids"] for r in rows(REFERENCE.get(name, name)) if r["arm"] == "plain"}


def table(name):
    ref = plain_ids(name)
    arms = defaultdict(lambda: {"n": 0, "s": 0.0, "cls": defaultdict(lambda: [0, 0.0]), "legs": defaultdict(lambda: [0, 0.0]),
                                "exact": 0, "calls": 0})
    for r in rows(name):
        a = arms[r["arm"]]
        a["n"] += r["n"]
        a["s"] += r["wall_s"]
        a["cls"][r["cls"]][0] += r["n"]
        a["cls"][r["cls"]][1] += r["wall_s"]
        a["legs"][r["leg"]][0] += r["n"]
        a["legs"][r["leg"]][1] += r["wall_s"]
        a["calls"] += 1
        a["exact"] += r["ids"] == ref[r["prompt"]] if ref else 0
    return arms, bool(ref)


def main():
    ok = True
    names = sys.argv[1:] or sorted(p.name for p in RUNS.iterdir() if (p / "rows.json").exists())
    for name in names:
        arms, has_ref = table(name)
        print(f"== {name}")
        for arm, a in arms.items():
            legs = " ".join(f"{v[0] / v[1]:.2f}" for _, v in sorted(a["legs"].items()))
            cls = " ".join(f"{c}={v[0] / v[1]:.2f}" for c, v in sorted(a["cls"].items()))
            exact = f"{a['exact']}/{a['calls']}" if has_ref else "no plain reference"
            print(f"  {arm:15s} {a['n'] / a['s']:8.2f} tok/s  {cls}  exact {exact}  legs {legs}")
            ok &= not has_ref or a["exact"] == a["calls"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
