#!/usr/bin/env python3
"""What the drafter would win at every position of a reference, for tuning a skip policy offline.

    survey.py REFERENCE.json OUT.json [K]      default K: 3 (one VERIFY block; its rewinds stay inside the ring)

For each prompt and each position t, one managed round from anchor ref[t], then a COMMIT that takes back the
accepted rows, so the next round starts one token later. OUT maps prompt -> one
[offered, accepted, rows, draft_us, verify_us, commit_us] row per position. Every emitted token must equal the
stock reference. Tuning only: run it on the held-out set, never on the receipt panel.
"""
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-12-15-gb10-dflash2-managed-decode"))
import rounds  # Args, live_eog, NATIVE: the #94 trace tool


def main():
    refs, out_path = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]).resolve()
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    os.chdir(rounds.NATIVE)
    sys.path.insert(0, str(rounds.NATIVE))
    import test_managed_live as live
    from layersplice import mailbox as mb
    draft = os.environ.get("DRAFT", str(Path.home() / "scratch/wAY-q4/dflash2-Q8_0.gguf"))
    w = live.Worker(f"survey-{os.getpid()}", rounds.Args, ["--draft-spec", "draft-dflash2", "--draft-model", draft])
    survey = {}
    try:
        for name, ref in refs.items():
            want = ref["ids"][:-1] if rounds.live_eog(ref) else ref["ids"]
            first, rows = w.start(ref["prompt_ids"]), []
            assert first == want[:1], f"{name}: first token differs from the stock reference"
            for t in range(len(want) - 1):
                toks, stats = w.round(want[t], min(k, len(want) - t - 2))  # the reference must hold the correction too
                assert toks == want[t + 1:t + 1 + len(toks)], f"{name} t={t}: IDs differ from the stock reference"
                rows.append(stats[:live.STATS])
                if stats[1]:
                    w.send([stats[1]], mb.FLAG_COMMIT)  # take the accepted rows back: the next anchor is ref[t + 1]
            survey[name] = rows
            n = len(rows)
            print(f"K={k} {name}: {n} positions, mean accepted {sum(r[1] for r in rows) / n:.3f}, "
                  f"draft_ms={sum(r[3] for r in rows) / n / 1e3:.2f} verify_ms={sum(r[4] for r in rows) / n / 1e3:.2f}", flush=True)
    finally:
        w.close()
    out_path.write_text(json.dumps(survey))


if __name__ == "__main__":
    main()
