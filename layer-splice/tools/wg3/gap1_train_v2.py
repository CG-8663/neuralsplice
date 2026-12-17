#!/usr/bin/env python3
"""agent pooled SPLM v2 trainer: concatenates oracle trace episodes, relabels
nothing, trains the repo bandit MLP at wider capacity, exports the SPLM v1
blob. Training rows = live door episodes only (no synthetic legs).

Reward per episode (repo trainer semantics):
  net_tok_s = 1000 * accepted / step_ms ; lambda_reject 0 (documented
  double-charge distortion), lambda_coherence 10 on anomalies.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

D = Path(os.environ.get("WROOT", Path.home() / "agent"))
PY = os.environ.get("PY", str(Path.home() / ".local/venvs/splice/bin/python"))


def main():
    # explicit allowlist: the ORACLE collectors only. Never glob - a
    # timed learned-arm trace (heldout data) or a pooled rerun here
    # would leak heldout into training (review finding, agent).
    allow = ["force0.jsonl", "force1.jsonl", "force3.jsonl",
             "force13.jsonl", "online.jsonl"]
    traces = [(D / "traces" / a) for a in allow if (D / "traces" / a).is_file()]
    rows = []
    per = {}
    for t in traces:
        n = 0
        for line in t.read_text().splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            # guard: parity and coherence must hold; anomalies are counted,
            # not trained on (the coherence penalty would double-count them)
            if e.get("parity_ok") == 1 and e.get("coherence_ok") == 1:
                rows.append(line)
                n += 1
        per[t.name] = n
    pooled = D / "traces" / "pooled-train.jsonl"
    pooled.write_text("".join(r + "\n" for r in rows))
    print("pooled episodes:", per, "total", len(rows))
    out = D / "splm" / "splm-v2.bin"
    r = subprocess.run([PY, str(D / "tools" / "metacontroller_train.py"),
                        "--episodes", str(pooled), "--out", str(out),
                        "--actions", "16", "--hidden", "256",
                        "--epochs", "400", "--lr", "1e-2"],
                       capture_output=True, text=True)
    print(r.stdout[-1500:])
    if r.returncode != 0:
        print(r.stderr[-2000:])
        sys.exit(1)
    print("wrote", out)


if __name__ == "__main__":
    main()
