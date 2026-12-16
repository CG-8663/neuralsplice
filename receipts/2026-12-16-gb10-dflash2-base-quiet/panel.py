#!/usr/bin/env python3
"""Matched base target on a quiet host: the #94 panel driver, pointed at this receipt's target.

    panel.py                          the panel ABBA (arms S, A, B of ../2026-12-15-gb10-dflash2-managed-decode/abba.py)
    panel.py --reference PROMPTS OUT  stock greedy reference for a tuning set, in the form rounds.py reads
    panel.py --summarize DIR          rebuild DIR/receipt.json

The target is the base model the drafter was trained on; the managed arm asks the drafter for its whole
trained block (B_WORKER, default --draft-n-max 7) and lets the door choose K each round (SPEC_K is the ceiling).
"""
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "2026-12-15-gb10-dflash2-managed-decode"
LANE = Path.home() / "scratch/fable-ns-proof2-v2"
os.environ.setdefault("R", str(LANE))
os.environ.setdefault("MODEL", str(LANE / "models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"))
os.environ.setdefault("PANEL", str(OLD / "panel-prompts.json"))
os.environ.setdefault("SPEC_K", "7")
sys.path.insert(0, str(OLD))
import abba as base

B_WORKER = os.environ.get("B_WORKER", "--draft-n-max 7").split()
drive, worker, env = base.ARMS["B"]
base.ARMS["B"] = (drive, worker + B_WORKER, env)

if __name__ == "__main__":
    if sys.argv[1:2] == ["--reference"]:
        out = Path(sys.argv[3]).resolve()
        rows = base.stock_leg(out.parent, out.stem, json.loads(Path(sys.argv[2]).read_text()), verbose=True)
        out.write_text(base.lines({r["prompt"]: {"prompt_ids": r["prompt_ids"], "ids": r["ids"], "text": r["text"]} for r in rows}))
        print("REFERENCE " + " ".join(f"{r['prompt']}:{len(r['ids'])}" for r in rows))
    elif sys.argv[1:2] == ["--summarize"]:
        r = base.summarize(Path(sys.argv[2]))
        print(json.dumps({k: r[k] for k in ("token_parity", "stock_tok_s", "plain_tok_s", "managed_tok_s", "speedup")}))
    else:
        sys.exit(base.main())
