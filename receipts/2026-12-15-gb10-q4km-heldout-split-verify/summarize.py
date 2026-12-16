#!/usr/bin/env python3
"""Rebuild summary.json from this receipt's rows, reference, costs and model hash.

abba.py's own SUMMARY line is not used: its metadata strings were left over from the RTX 5060 Ti driver it was
adapted from. Run from this directory; with --check, exit 1 unless summary.json is reproduced byte for byte.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EOG = 248046
POOLED_MIN, PROMPT_MIN = 1.05, 0.97


def build():
    rows = json.loads((HERE / "heldout-rows.json").read_text())
    ref = json.loads((HERE / "heldout-reference.json").read_text())
    exact = trailing = 0
    for r in rows:
        want = ref[r["prompt"]]["reference_ids"]
        if r["ids"] == want:
            exact += 1
        elif r["ids"] == want[:-1] and want[-1] == EOG:
            trailing += 1   # stock returns its end-of-generation token; the driver stops before emitting it
        else:
            raise SystemExit(f"{r['label']} {r['prompt']}: differs from the stock reference")
    arm = {a: [r for r in rows if r["arm"] == a] for a in "ABC"}

    def sec(s):
        return sum(r["decode_s"] for r in s)

    def tok(s):
        return sum(r["n_decode"] for r in s)

    a, b, c = arm["A"], arm["B"], arm["C"]
    pairs = []
    for i in range(1, 5):
        ai = [r for r in a if r["label"] == f"A{i}"]
        bi = [r for r in b if r["label"] == f"B{i}"]
        pairs.append({"pair": i, "plain_tok_s": round(tok(ai) / sec(ai), 3),
                      "splice_tok_s": round(tok(bi) / sec(bi), 3), "speedup": round(sec(ai) / sec(bi), 4)})
    domains = {}
    for d in dict.fromkeys(r["domain"] for r in rows):
        ad = [r for r in a if r["domain"] == d]
        bd = [r for r in b if r["domain"] == d]
        domains[d] = {"speedup": round(sec(ad) / sec(bd), 4), "accepted": sum(r["accepted"] for r in bd),
                      "offered": sum(r["offered"] for r in bd)}
    per = {}
    prompts = {}
    for p in ref:
        ap = [r for r in a if r["prompt"] == p]
        bp = [r for r in b if r["prompt"] == p]
        per[p] = sec(ap) / sec(bp)
        prompts[p] = {"speedup": round(per[p], 4), "n_decode": bp[0]["n_decode"],
                      "accepted": sum(r["accepted"] for r in bp), "offered": sum(r["offered"] for r in bp)}
    cost = {}
    for line in (HERE / "costs.log").read_text().splitlines():
        m = re.search(r"pass=(\d) arm=(\S+) .*ms_per_cycle=([0-9.]+)", line)
        if m:
            cost.setdefault(m[2], []).append(float(m[3]))
    a1 = [r for r in a if r["label"] == "A1"]
    pooled = sec(a) / sec(b)
    return {
        "target": "NVIDIA GB10 (DGX Spark), CUDA cc 12.1, sm_121, full offload 42/42, unified memory",
        "model": "cos401-qwen4-35b-jwcore-r13-Q4_K_M.gguf",
        "model_sha256": (HERE / "model.sha256").read_text().split()[0],
        "neuralsplice": "main c57d0b8 (opt-in worker; arm B sets LS_Q4_SPLIT_VERIFY=1)",
        "llama": "clean fb8774a79f7138415cb6d48d5fc85c632bfcdc0f + layer-splice/native/llama-cuda-verify.patch at "
                 "c57d0b8; stock reference: clean fb8774a7 llama-server",
        "panel": "held-out 8 prompts x up to 128 tokens, chat template, greedy, --stop-on-eog; "
                 "order C1 A1 B1 B2 A2 A3 B3 B4 A4",
        "exactness": {"plain": "36/36", "ngram8": "176/176", "resident": "176/176 rows, 16/16 rollbacks"},
        "token_parity": f"{exact + trailing}/{len(rows)} legs match the stock greedy reference: {exact} exactly, "
                        f"{trailing} up to stock's trailing end-of-generation token {EOG}",
        "plain_tok_s": round(tok(a) / sec(a), 3), "splice_tok_s": round(tok(b) / sec(b), 3),
        "plain_flag_on_tok_s": round(tok(c) / sec(c), 3),
        "speedup": round(pooled, 4), "c1_vs_a1": round(sec(a1) / sec(c), 4),
        "pairs": pairs, "domains": domains, "prompts": prompts,
        "accepted": sum(r["accepted"] for r in b), "offered": sum(r["offered"] for r in b),
        "verify_cost_ms": {"mono (flag unset, n_rs_seq 0)": cost["mono"], "W1": cost["1"], "W2": cost["2"],
                           "W3": cost["3"], "W4": cost["4"], "cycle 4,1": cost["4,1"]},
        "default_on_bar": {"pooled_min": POOLED_MIN, "prompt_min": PROMPT_MIN,
                           "result": "FAIL" if pooled < POOLED_MIN or min(per.values()) < PROMPT_MIN else "PASS",
                           "misses": ([f"pooled {pooled:.3f} < {POOLED_MIN}"] if pooled < POOLED_MIN else [])
                           + [f"{p} {v:.3f} < {PROMPT_MIN}" for p, v in per.items() if v < PROMPT_MIN]},
    }


if __name__ == "__main__":
    text = json.dumps(build(), indent=1) + "\n"
    out = HERE / "summary.json"
    if "--check" in sys.argv:
        sys.exit(0 if out.read_text() == text else 1)
    out.write_text(text)
