#!/usr/bin/env python3
"""Qwen4-35B-A3B engine-native MTP bench on MLX (omarchy-mlx Vulkan build).

v2: adds a plain2 determinism arm, per-prompt token ids, draft-acceptance
counts and first-divergence indices. Decode tok/s excludes prefill.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import mlx.core as mx


def run_prompt(model, tok, prompt_ids, arm, draft, num_draft, max_tokens):
    from mlx_lm.generate import generate_step, speculative_generate_step

    x = mx.array(prompt_ids)
    t0 = time.perf_counter()
    if arm in ("plain", "plain2"):
        gen = generate_step(x, model, max_tokens=max_tokens)
    else:
        gen = speculative_generate_step(
            x, model, draft, num_draft_tokens=num_draft,
            max_tokens=max_tokens)
    first = None
    tokens = []
    accepted = 0
    offered = 0
    for t in gen:
        tok_i = t[0] if isinstance(t, tuple) else t
        ti = int(tok_i.item()) if hasattr(tok_i, "item") else int(tok_i)
        if first is None:
            first = time.perf_counter()
        tokens.append(ti)
        if len(t) > 2 and t[2] is not None:
            offered += 1
            if t[2] is True:
                accepted += 1
        if len(tokens) >= max_tokens:
            break
    wall = time.perf_counter() - t0
    prefill_s = (first - t0) if first is not None else wall
    decode_s = wall - prefill_s
    return {
        "ids": tokens,
        "n_prompt": len(prompt_ids),
        "prefill_s": round(prefill_s, 3),
        "decode_s": round(decode_s, 3),
        "decode_tok_s": round(len(tokens) / decode_s, 3) if decode_s > 0 else None,
        "prefill_tok_s": round(len(prompt_ids) / prefill_s, 1) if prefill_s > 0 else None,
        "sha": hashlib.sha256(",".join(map(str, tokens)).encode()).hexdigest(),
        "draft_accepted": accepted,
        "draft_offered": offered,
    }


def first_diff(a, b):
    for i, (u, v) in enumerate(zip(a, b)):
        if u != v:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--panel", required=True)
    ap.add_argument("--gen", type=int, default=192)
    ap.add_argument("--ks", default="1,2,3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    prompts = json.loads(Path(args.panel).read_text())
    if args.limit:
        prompts = prompts[: args.limit]
    ks = [int(k) for k in args.ks.split(",") if k.strip()]

    from mlx_lm import load

    t0 = time.perf_counter()
    model, tok = load(
        args.model, trust_remote_code=True,
        tokenizer_config={"trust_remote_code": True})
    print(f"LOAD_S {time.perf_counter() - t0:.1f}", flush=True)
    draft = model.mtp_draft
    print("MTP_DRAFT", "yes" if draft is not None else "no", flush=True)
    if draft is None and ks:
        raise SystemExit("checkpoint has no MTP draft head; --ks must be empty")

    arms = ["plain", "plain2"] + ["mtp" + str(k) for k in ks]
    spec_arms = [a for a in arms if a.startswith("mtp")]
    rows = []
    for pi, p in enumerate(prompts):
        ids = tok.encode(p["text"])
        order = arms if pi % 2 == 0 else list(reversed(arms))
        by_arm = {}
        for arm in order:
            if arm in ("plain", "plain2"):
                r = run_prompt(model, tok, ids, "plain", None, 0, args.gen)
            else:
                r = run_prompt(model, tok, ids, "mtp",
                               draft, int(arm[3:]), args.gen)
            r["arm"] = arm
            r["prompt"] = p["id"]
            by_arm[arm] = r
            rows.append(r)
            print(p["id"], arm, "decode_tok_s=" + str(r["decode_tok_s"]),
                  "accepted=" + str(r["draft_accepted"]) + "/"
                  + str(r["draft_offered"]),
                  "sha=" + r["sha"][:12], flush=True)
        base = by_arm["plain"]["ids"]
        rep = by_arm["plain2"]["ids"]
        det = "identical" if rep == base else "DIFF@" + str(first_diff(base, rep))
        print(p["id"], "plain2-vs-plain", det, flush=True)
        for arm in spec_arms:
            a = by_arm[arm]["ids"]
            fd = first_diff(base, a)
            by_arm[arm]["first_diff"] = fd
            by_arm[arm]["parity"] = "identical" if fd is None else "DIFF@" + str(fd)
            if fd is not None:
                print("PARITY-DIFF", p["id"], arm, "first_diff=" + str(fd), flush=True)

    out = {
        "model": args.model,
        "panel": args.panel,
        "gen": args.gen,
        "rows": rows,
        "arms": {},
    }
    for arm in arms:
        rs = [r for r in rows if r["arm"] == arm]
        rates = sorted(r["decode_tok_s"] for r in rs if r["decode_tok_s"])
        med = rates[len(rates) // 2] if rates else None
        entry = {
            "decode_tok_s_median": med,
            "decode_tok_s_all": rates,
            "prompts": len(rs),
        }
        if arm in spec_arms:
            ident = sum(1 for r in rs if r.get("parity") == "identical")
            entry["parity"] = str(ident) + "/" + str(len(rs))
            acc = sum(r["draft_accepted"] for r in rs)
            off = sum(r["draft_offered"] for r in rs)
            entry["draft_accept_share"] = round(acc / off, 4) if off else None
            entry["first_diffs"] = [
                {"prompt": r["prompt"], "first_diff": r["first_diff"]}
                for r in rs if r.get("first_diff") is not None]
        out["arms"][arm] = entry
    plain_med = out["arms"]["plain"]["decode_tok_s_median"]
    for arm in spec_arms:
        med = out["arms"][arm]["decode_tok_s_median"]
        out["arms"][arm]["speedup_vs_plain"] = (
            round(med / plain_med, 4) if med and plain_med else None)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["arms"], indent=2), flush=True)


if __name__ == "__main__":
    main()
