#!/usr/bin/env python3
"""Read every ls_bench report of the margin-veto panel and judge the pre-registered gates.

usage: summarize.py OUT_DIR [--check]   (OUT_DIR holds abba-*/PROMPT-repN/ARM.json; writes OUT_DIR/summary.json)

Per arm, speed = decode tokens of all its runs / decode seconds of all its runs. No run is dropped and no
median is taken, so a slow repeat counts against its arm.
"""
import glob
import json
import os
import sys

ARMS = ("g13c", "specsplit", "specveto")


def load(out):
    rows = []
    for path in sorted(glob.glob(f"{out}/abba-*/*/*.json")):
        arm = os.path.basename(path)[:-5]
        if arm not in ARMS:
            continue
        half, cell = path.split(os.sep)[-3:-1]
        prompt, rep = cell.rsplit("-rep", 1)
        r = json.load(open(path))["arms"][arm]
        rows.append({"half": half, "prompt": prompt, "rep": int(rep), "arm": arm, "tokens": r["tokens"],
                     "n_decode": len(r["tokens"]) - 1, "decode_s": r["decode_s"], "prefill_s": r["prefill_s"],
                     "spec": r.get("spec")})
    return rows


def speed(rows):
    return sum(r["n_decode"] for r in rows) / sum(r["decode_s"] for r in rows)


def summarize(rows):
    prompts = sorted({r["prompt"] for r in rows})
    by = {a: [r for r in rows if r["arm"] == a] for a in ARMS}
    ref = {p: next(r["tokens"] for r in by["g13c"] if r["prompt"] == p) for p in prompts}
    exact = {a: sum(r["tokens"] == ref[r["prompt"]] for r in by[a]) for a in ARMS}
    per_prompt = {}
    for p in prompts:
        s = {a: speed([r for r in by[a] if r["prompt"] == p]) for a in ARMS}
        per_prompt[p] = {"tok_s": {a: round(v, 3) for a, v in s.items()},
                         "veto_over_plain": round(s["specveto"] / s["g13c"], 4),
                         "static_over_plain": round(s["specsplit"] / s["g13c"], 4)}
    pooled = {a: speed(by[a]) for a in ARMS}
    spec = {}
    for a in ("specsplit", "specveto"):
        keys = ("offered", "accepted", "vetoed", "rounds", "tie_guarded")
        spec[a] = {k: sum((r["spec"] or {}).get(k, 0) for r in by[a]) for k in keys}
    veto_plain = pooled["specveto"] / pooled["g13c"]
    veto_static = pooled["specveto"] / pooled["specsplit"]
    wins = sum(v["veto_over_plain"] >= 1.0 for v in per_prompt.values())
    return {
        "runs": {a: len(by[a]) for a in ARMS},
        "exact_runs": exact,
        "pooled_tok_s": {a: round(v, 3) for a, v in pooled.items()},
        "veto_over_plain": round(veto_plain, 4),
        "static_over_plain": round(pooled["specsplit"] / pooled["g13c"], 4),
        "veto_over_static": round(veto_static, 4),
        "per_prompt": per_prompt,
        "spec_counters": spec,
        "gates": {
            "1_exact": all(exact[a] == len(by[a]) for a in ARMS),
            "3_win": veto_plain > 1.0 and wins >= 3,
            "4_veto": veto_static >= 1.0,
            "prompts_at_or_above_plain": f"{wins}/{len(prompts)}",
        },
    }


if __name__ == "__main__":
    out = sys.argv[1]
    rows = load(out)
    if not rows:
        sys.exit(f"no run reports under {out}/abba-*")
    summary = summarize(rows)
    path = f"{out}/summary.json"
    if "--check" in sys.argv:
        assert json.load(open(path)) == summary, "summary.json does not match the rows"
        print("summary.json matches the rows")
    else:
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
        print(json.dumps(summary, indent=2))
