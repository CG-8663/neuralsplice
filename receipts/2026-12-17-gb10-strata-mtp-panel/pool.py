#!/usr/bin/env python3
"""Recompute panel-summary.json from the four raw legs per K.

    python3 pool.py            # writes panel-summary.json next to this file
    python3 pool.py --check    # verify panel-summary.json matches the legs
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KS = ("1", "2", "3")
LEGS = ("P1", "M1", "M2", "P2")


def pooled(k):
    ps = pt = ss = st = rounds = 0.0
    identical = total = 0
    for leg in LEGS:
        text = (HERE / f"strata-panel-k{k}" / f"{leg}.txt").read_text()
        for m in re.finditer(r"plain decode 192 tokens ([\d.]+) s", text):
            pt += 192
            ps += float(m.group(1))
        if not leg.startswith("M"):
            continue
        for m in re.finditer(
            r"spec K=\d+: 192 tokens, (\d+) rounds \([\d.]+ tok/round\), decode ([\d.]+) s",
            text,
        ):
            st += 192
            ss += float(m.group(2))
            rounds += int(m.group(1))
        sm = re.search(r"SUMMARY: (\d+) / (\d+) prompts identical", text)
        identical += int(sm.group(1))
        total += int(sm.group(2))
    plain, spec = pt / ps, st / ss
    return {
        "plain_tok_s": round(plain, 2),
        "spec_tok_s": round(spec, 2),
        "speedup": round(spec / plain, 4),
        "prompt_legs_identical": f"{identical}/{total}",
        "tokens_per_round": round(st / rounds, 3) if rounds else None,
    }


def build():
    ks = {k: pooled(k) for k in KS}
    best = max(ks, key=lambda k: ks[k]["speedup"])
    return {
        "engine": "strata-q4-lite",
        "host": "DGX Spark GB10",
        "model": "Qwen4-35B-A3B-Compact.strata",
        "drafter": "Qwen4-35B-A3B-MTP.strata (engine-native MTP, no NeuralSplice worker)",
        "n_decode": 192,
        "prompts_per_leg": 12,
        "legs_per_k": list(LEGS),
        "ks": ks,
        "best_k": int(best),
    }


if __name__ == "__main__":
    summary = build()
    out = HERE / "panel-summary.json"
    if "--check" in sys.argv:
        if json.loads(out.read_text()) != summary:
            raise SystemExit("panel-summary.json is stale: rerun pool.py")
        print("panel-summary.json matches the raw legs")
    else:
        out.write_text(json.dumps(summary, indent=1) + "\n")
        print(f"wrote {out}")
