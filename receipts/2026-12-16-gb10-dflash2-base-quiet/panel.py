#!/usr/bin/env python3
"""Matched base target on a quiet host: the #94 panel driver, pointed at this receipt's target.

    panel.py                          the panel ABBA (arms S, A, B of ../2026-12-15-gb10-dflash2-managed-decode/abba.py)
    panel.py --reference PROMPTS OUT  stock greedy reference for a tuning set, in the form rounds.py reads
    panel.py --check PROMPTS REF DIR  the managed arm alone over a tuning set, IDs checked against REF
    panel.py --summarize DIR          rebuild DIR/receipt.json

The target is the base model the drafter was trained on. Arm B is the default path: the door's default ceiling
(SPEC_K 4), no extra worker flag (B_WORKER), the door's reflex deciding each round whether to draft.
A_MODE picks what B is measured against: "plain" (default; a worker with no drafter, as in #94) or "fixed"
(the same managed worker with LS_MANAGED_REFLEX=0: the ceiling every round). PAIRS defaults to 2 here.
"""
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "2026-12-15-gb10-dflash2-managed-decode"
LANE = Path.home() / "scratch/fable-ns-proof2-v2"
os.environ.setdefault("R", str(LANE))
os.environ.setdefault("MODEL", str(LANE / "models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"))
os.environ.setdefault("PANEL", str(OLD / "panel-prompts.json"))
os.environ.setdefault("SPEC_K", "4")
os.environ.setdefault("PAIRS", "2")
sys.path.insert(0, str(OLD))
import abba as base

B_WORKER = os.environ.get("B_WORKER", "").split()
A_MODE = os.environ.get("A_MODE", "plain")
drive, worker, env = base.ARMS["B"]
base.ARMS["B"] = (drive, worker + B_WORKER, env)
if A_MODE == "fixed":
    # The managed worker again, with the reflex off: every leg must then admit split VERIFY and the drafter.
    base.ARMS["A"] = (drive, worker + B_WORKER, dict(env, LS_MANAGED_REFLEX="0"))
    _admission = base.require_admission
    base.require_admission = lambda text, arm, label: _admission(text, "B", label)
else:
    assert A_MODE == "plain", A_MODE
_parse = base.parse_drive


def parse_drive(text):
    """abba.py's row plus the rounds in which the drafter offered something."""
    row, drafted = _parse(text), re.search(r" drafted=(\d+)", text)
    row["drafted"] = int(drafted[1]) if drafted else 0
    return row


assert parse_drive("tokens: 1\nprefill 0.1s  decode 1.0s (1.0 tok/s)\nmanaged: rounds=5 verify_rows=9 draft_us=1 verify_us=2 "
                   "commit_us=3 drafted=4\n")["drafted"] == 4
base.parse_drive = parse_drive

if __name__ == "__main__":
    if sys.argv[1:2] == ["--reference"]:
        out = Path(sys.argv[3]).resolve()
        rows = base.stock_leg(out.parent, out.stem, json.loads(Path(sys.argv[2]).read_text()), verbose=True)
        out.write_text(base.lines({r["prompt"]: {"prompt_ids": r["prompt_ids"], "ids": r["ids"], "text": r["text"]} for r in rows}))
        print("REFERENCE " + " ".join(f"{r['prompt']}:{len(r['ids'])}" for r in rows))
    elif sys.argv[1:2] == ["--check"]:
        refs, out = json.loads(Path(sys.argv[3]).read_text()), Path(sys.argv[4]).resolve()
        out.mkdir(parents=True, exist_ok=True)
        sys.path.insert(0, str(base.HC.parent))  # run_one imports layersplice.mailbox
        rows = []
        for p in json.loads(Path(sys.argv[2]).read_text()):
            row = base.run_one(out, "B0", "B", p["id"], refs[p["id"]]["prompt_ids"], base.N_DECODE)
            if not base.matches(row["ids"], refs[p["id"]]["ids"], base.N_DECODE):
                raise AssertionError(f"{p['id']}: token IDs differ from the stock greedy reference")
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "ids"}), flush=True)
        out.joinpath("rows.json").write_text(base.lines(rows))
    elif sys.argv[1:2] == ["--summarize"]:
        r = base.summarize(Path(sys.argv[2]))
        print(json.dumps({k: r[k] for k in ("token_parity", "stock_tok_s", "plain_tok_s", "managed_tok_s", "speedup")}))
    else:
        before = set(base.R.glob("panel-*"))
        rc = base.main()
        for out in set(base.R.glob("panel-*")) - before:
            # What the two arms were: abba.py's meta does not know arm A can be the fixed-K managed worker.
            out.joinpath("arms.json").write_text(json.dumps({
                "A": "managed worker, LS_MANAGED_REFLEX=0 (ceiling every round)" if A_MODE == "fixed" else "plain worker, no drafter",
                "B": "managed worker, default (reflex on)", "spec_k": int(os.environ["SPEC_K"]), "b_worker_flags": B_WORKER,
            }, indent=1) + "\n")
        sys.exit(rc)
