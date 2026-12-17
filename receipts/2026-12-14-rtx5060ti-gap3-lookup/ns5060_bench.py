#!/usr/bin/env python3
"""Matched ABBA on RTX 5060 Ti: plain decode vs prompt-lookup speculative
(NeuralSplice same-engine fixed policy) on Inkling-2-Mini-4bit.

Usage: ns5060_bench.py [tokens] ; JSON to stdout.
Arms: "native" (generate_step) and "lookupK" (speculative_generate_step,
draft_model=None -> prompt-lookup self-draft, exact token parity).
"""
import argparse
import hashlib
import json
import os
import sys
import time

import mlx.core as mx
from mlx_lm.utils import load
from mlx_lm.generate import generate_step, speculative_generate_step, generation_stream

PROMPTS = [
    "Explain why a blue sky appears blue to a person standing outside on a clear day.",
    "Write a haiku about a robot learning to paint watercolors.",
    "What are three differences between TCP and UDP?",
    "Summarize the plot of Romeo and Juliet in two sentences.",
]

def run_arm(model, tokenizer, prompt_text, arm, k, max_tokens):
    ids = tokenizer.encode(prompt_text)
    x = mx.array(ids)
    tokens = []
    t0 = time.perf_counter()
    if arm == "native":
        gen = generate_step(x, model, max_tokens=max_tokens)
    else:
        gen = speculative_generate_step(
            x, model, None, num_draft_tokens=k, max_tokens=max_tokens)
    # generator yields mx arrays; take scalar ints
    first = None
    for t in gen:
        tok = t[0] if isinstance(t, tuple) else t
        ti = int(tok.item()) if hasattr(tok, "item") else int(tok)
        if first is None:
            first = time.perf_counter()
        tokens.append(ti)
        if len(tokens) >= max_tokens:
            break
    wall = time.perf_counter() - t0
    prefill = (first - t0) if first else wall
    decode = wall - prefill
    return {
        "tokens": tokens,
        "n_prefill": len(ids),
        "n_decode": len(tokens),
        "prefill_s": round(prefill, 3),
        "decode_s": round(decode, 3),
        "wall_s": round(wall, 3),
        "decode_tok_s": round(len(tokens) / decode, 2) if decode > 0 else None,
        "prefill_tok_s": round(len(ids) / prefill, 1) if prefill > 0 else None,
        "sha": hashlib.sha256(",".join(map(str, tokens)).encode()).hexdigest()[:16],
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tokens", type=int, nargs="?", default=128)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--model", default="mlx-community/Inkling-2-Mini-4bit")
    args = ap.parse_args()
    model, tokenizer = load(args.model)
    out = {"model": args.model, "session": "agent-ns5060",
           "prompts": PROMPTS, "arms": {}, "pairs": []}
    for pi, p in enumerate(PROMPTS):
        # ABBA: native, spec, spec, native
        legs = {}
        for arm in ("native", f"lookup{args.k}", f"lookup{args.k}", "native"):
            r = run_arm(model, tokenizer, p, arm.split("1")[0] if arm.startswith("lookup") else arm,
                        args.k, args.tokens)
            legs.setdefault(arm, []).append(r)
            print(f"[{pi}:{arm}] {r['decode_tok_s']} tok/s sha={r['sha']}",
                  file=sys.stderr, flush=True)
        n0, n1 = legs["native"]
        s0, s1 = legs[f"lookup{args.k}"]
        parity = n0["tokens"] == s0["tokens"] and n0["tokens"] == s1["tokens"]
        pair = {
            "prompt": p, "n_prefill": n0["n_prefill"],
            "native": [n0, n1], f"lookup{args.k}": [s0, s1],
            "native_tok_s": [n0["decode_tok_s"], n1["decode_tok_s"]],
            "spec_tok_s": [s0["decode_tok_s"], s1["decode_tok_s"]],
            "parity": parity,
            "native_sha": [n0["sha"], n1["sha"]],
            "spec_sha": [s0["sha"], s1["sha"]],
        }
        out["pairs"].append(pair)
        print("JSON:" + json.dumps(pair), flush=True)
    print("JSONDONE:" + json.dumps({"legs": len(out["pairs"]),
        "parity_all": all(q["parity"] for q in out["pairs"])}), flush=True)

if __name__ == "__main__":
    sys.exit(main())
