#!/usr/bin/env python3
"""Re-derive each engines-table speedup from its per-leg rows, independently of the paper generator.

For every managed-decode row pinned in paper/verified_receipts.json, decode tok/s of the managed (B) legs over
the plain (A) legs, from rows.json (sum n_decode / sum decode_s, prefill excluded), must equal the speedup the
sibling receipt.json states, within TOL. Exit 0 only if every row agrees.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = ROOT / "paper" / "verified_receipts.json"
ROWS_KEYS = ("ENGNGM1ROWS", "ENGVULKANM1ROWS", "VROWS3090", "ENGNG5060ROWS", "DFLASH25060ROWS", "ENGSTRATA3090ROWS")
TOL = 2e-3


def decode_rate(legs):
    return sum(r["n_decode"] for r in legs) / sum(r["decode_s"] for r in legs)


def ratio(rows):
    plain = [r for r in rows if r.get("arm") == "A"]
    managed = [r for r in rows if r.get("arm") == "B"]
    if not plain or not managed:
        raise ValueError("rows need both plain (A) and managed (B) legs")
    return decode_rate(managed) / decode_rate(plain)


def main():
    pins = json.loads(PINS.read_text())
    bad = 0
    for key in ROWS_KEYS:
        rows_path = ROOT / pins[key]["path"]
        rows = json.loads(rows_path.read_text())
        rows = rows if isinstance(rows, list) else rows["rows"]
        stated = json.loads((rows_path.parent / "receipt.json").read_text())["speedup"]
        got = ratio(rows)
        ok = abs(got - stated) <= TOL
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {key:<16} from rows {got:.3f}  receipt {stated:.3f}  ({rows_path.parent.name})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
