#!/usr/bin/env python3
"""Pre-screen the default-on bar for managed Qwen4 split VERIFY on a card's measured costs.

Bar (set 2026-12-15): every leg token-identical to stock (checked on hardware, not here),
held-out pooled >= 1.05x plain, and every held-out prompt >= 0.97x plain.

Replays recorded greedy streams through the shipped no-drafter lookup gate (n=5, no
coherence clamp, K<=3) using gate_sim.py from the RTX 5060 Ti split-VERIFY receipt. On that
receipt gate_sim matched hardware round counts and ran about 2% optimistic on wall time, so a
pass here is necessary but not sufficient: the hardware held-out panel decides.

Costs come from the card's test_cuda_verify cost line ("Cost of one W-row all-logit decode")
and its 4,1 shape-cycle microbench. Defaults are the RTX 5060 Ti IQ2X-mix numbers.
Exit status 0 means the held-out panel passes the bar in replay.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "receipts/2026-12-14-rtx5060ti-qwen4-split-verify"
POOLED_MIN = 1.05
PROMPT_MIN = 0.97


def load_gate_sim():
    # A fresh module per replay: gate_sim keeps its cost model in module globals.
    spec = importlib.util.spec_from_file_location("gate_sim", RECEIPT / "gate_sim.py")
    assert spec and spec.loader, RECEIPT / "gate_sim.py"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def replay(ref, rows, mono, ver, switch, ring_tax):
    """Return (pooled plain/composite speedup, {prompt: speedup}) for one panel."""
    g = load_gate_sim()
    vars(g).update(MONO=mono, VER=dict(ver))
    streams = {r["prompt"]: r["ids"] for r in rows}   # every leg of a prompt is identical
    per_prompt, plain_all, splice_all = {}, 0.0, 0.0
    for p, s in streams.items():
        want = ref[p]["reference_ids"]
        n = len(want)
        s = s[:n] if want[-1:] != s[n - 1:n] else s   # same stop rule as gate_sim.main
        if not s:
            continue   # stock ended at once; nothing is decoded in either arm
        t_splice, _, _ = g.simulate(ref[p]["prompt_ids"], s, g.Gate(mode="price", n=5, clamp=False), switch, True)
        t_splice *= 1 + ring_tax
        t_plain = mono * len(s)
        plain_all += t_plain
        splice_all += t_splice
        per_prompt[p] = t_plain / t_splice
    return plain_all / splice_all, per_prompt


def verdict(pooled, per_prompt, pooled_min=POOLED_MIN, prompt_min=PROMPT_MIN):
    """List every way the panel misses the bar; empty means it passes."""
    misses = [f"pooled {pooled:.3f} < {pooled_min}"] if pooled < pooled_min else []
    misses += [f"{p} {v:.3f} < {prompt_min}" for p, v in sorted(per_prompt.items()) if v < prompt_min]
    return misses


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pre-screen the split-VERIFY default-on bar in replay.")
    ap.add_argument("--mono", type=float, default=9.2, help="one-row decode ms")
    ap.add_argument("--ver", default="13.6,17.0,21.5", help="2,3,4-row VERIFY ms")
    ap.add_argument("--switch", type=float, default=3.5, help="ms per change between one and several rows")
    ap.add_argument("--ring-tax", type=float, default=0.008, help="fractional plain-token cost of the ring")
    ap.add_argument("--heldout", nargs=2, metavar=("REF", "ROWS"),
                    default=[RECEIPT / "heldout-reference.json", RECEIPT / "heldout-rows.json"])
    ap.add_argument("--dev", nargs=2, metavar=("REF", "ROWS"),
                    default=[RECEIPT / "panel3-reference.json", RECEIPT / "panel3-rows.json"])
    a = ap.parse_args(argv)
    ver = dict(zip((2, 3, 4), (float(x) for x in a.ver.split(","))))
    if len(ver) != 3:
        ap.error("--ver needs three values: 2,3,4-row VERIFY ms")
    for name, (ref, rows) in (("dev", a.dev), ("held-out", a.heldout)):
        pooled, per = replay(json.loads(Path(ref).read_text()), json.loads(Path(rows).read_text()),
                             a.mono, ver, a.switch, a.ring_tax)
        print(f"{name:8s} pooled {pooled:.3f} | " + " ".join(f"{p}:{v:.3f}" for p, v in sorted(per.items())))
    misses = verdict(pooled, per)
    print("held-out bar: " + ("PASS (replay; the hardware panel decides)" if not misses else "FAIL: " + "; ".join(misses)))
    return 1 if misses else 0


if __name__ == "__main__":
    sys.exit(main())
