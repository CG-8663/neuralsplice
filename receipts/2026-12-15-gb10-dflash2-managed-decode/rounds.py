#!/usr/bin/env python3
"""Per-round trace of managed decode on one resident worker: what each K costs and accepts.

    rounds.py REFERENCE.json OUT.json [K ...]     default K: 3 2 1 0
    rounds.py --stats OUT.json                    per-K cost and how many rounds accept at least j proposals

REFERENCE.json is an abba.py panel's reference.json (prompt IDs and stock token IDs). Every pass must
reproduce the stock IDs; the trace holds one [offered, accepted, rows, draft_us, verify_us, commit_us]
row per round. Tuning only: run it on the held-out set, never on the receipt panel.
"""
import json
import os
from pathlib import Path
import sys

HOME = Path.home()
NATIVE = Path(__file__).resolve().parents[2] / "layer-splice/native"


class Args:
    target = os.environ.get("MODEL", str(HOME / "models/gguf/Swift-Qwen4-35B-A3B-g31-Q4_K_M.gguf"))
    n_ctx, n_gpu_layers, worker = 4096, 99, os.environ.get("WORKER_FLAGS", "").split()  # e.g. --draft-n-max 7


def main():
    refs, out_path = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]).resolve()
    os.chdir(NATIVE)  # test_managed_live starts ./ls-worker-llamacpp
    sys.path.insert(0, str(NATIVE))
    import test_managed_live as live
    ks = [int(k) for k in sys.argv[3:]] or [3, 2, 1, 0]
    draft = os.environ.get("DRAFT", str(HOME / "scratch/agent-q4/dflash2-Q8_0.gguf"))
    spec = os.environ.get("DRAFT_SPEC", "draft-dflash2")  # draft-mtp runs on the target's own NextN head
    flags = ["--draft-spec", spec] + (["--draft-model", draft] if spec != "draft-mtp" else [])
    w = live.Worker(f"rounds-{os.getpid()}", Args, flags)
    trace = {}
    try:
        for k in ks:
            for name, ref in refs.items():
                want = ref["ids"] if not live_eog(ref) else ref["ids"][:-1]
                out, rounds = w.start(ref["prompt_ids"]), []
                while len(out) < len(want):
                    toks, stats = w.round(out[-1], min(k, len(want) - len(out) - 1))
                    out += toks
                    rounds.append(stats[:live.STATS])
                assert out == want, f"K={k} {name}: IDs differ from the stock reference"
                trace[f"{k}/{name}"] = rounds
                n = len(rounds)
                print(f"K={k} {name}: {len(want)} IDs identical, rounds={n} accepted={sum(r[1] for r in rounds)} "
                      f"draft_ms={sum(r[3] for r in rounds) / n / 1e3:.2f} verify_ms={sum(r[4] for r in rounds) / n / 1e3:.2f}",
                      flush=True)
    finally:
        w.close()
    out_path.write_text(json.dumps(trace))


def stats(trace):
    """Per K: rounds, mean draft and verify ms, tokens per round, and s_j = share of rounds accepting >= j."""
    out = {}
    for k in sorted({key.split("/")[0] for key in trace}, key=int):
        rs = [r for key, rows in trace.items() if key.split("/")[0] == k for r in rows]
        n = len(rs)
        out[k] = {"rounds": n, "draft_ms": round(sum(r[3] for r in rs) / n / 1e3, 2),
                  "verify_ms": round(sum(r[4] for r in rs) / n / 1e3, 2),
                  "tokens_per_round": round(sum(r[1] for r in rs) / n + 1, 3),
                  "survive": [round(sum(r[1] >= j for r in rs) / n, 3) for j in range(1, int(k) + 1)]}
    return out


_t = stats({"2/a": [[2, 2, 3, 1000, 4000, 0], [2, 0, 3, 3000, 6000, 0]], "0/a": [[0, 0, 1, 0, 2000, 0]]})
assert _t["2"] == {"rounds": 2, "draft_ms": 2.0, "verify_ms": 5.0, "tokens_per_round": 2.0, "survive": [0.5, 0.5]}
assert _t["0"]["survive"] == [] and _t["0"]["verify_ms"] == 2.0


def live_eog(ref):
    """abba.py's rule: a stock pass shorter than the cap ended on the end-of-generation token."""
    return len(ref["ids"]) < int(os.environ.get("N_DECODE", 192))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stats"]:
        print(json.dumps(stats(json.loads(Path(sys.argv[2]).read_text())), indent=1))
    else:
        main()
