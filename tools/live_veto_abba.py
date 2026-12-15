#!/usr/bin/env python3
"""Owner C paired wall-clock ABBA: margin-gated veto vs always-spec vs monolith.

Each rep runs the mirrored ABBA order mono -> spec -> veto -> veto -> spec ->
mono on the same prompt, so ordering bias has a mirrored counter-arm. Arms
(same prompts, same models, strict greedy everywhere):
  mono  - target decodes 1 token/step, no draft
  spec  - draft proposes k, target verifies each round (lossless spec decode)
  veto  - draft proposes k; if min proposal margin < floor the round runs a
          monolith step instead of the k-wide verify (DISABLE_SPEC analog)

Losslessness: spec/veto emit only target greedy argmax tokens. The FULL
generated id sequence of every spec/veto rep is compared against the mono rep
from the same mirrored half; a rep whose output differs from mono has its
elapsed_s nullified in the receipt (non-identical timings are never reported).

MEASURED caveat (2026-12-14, Owner C root cause): on a QUANTIZED target the
batched verify forward's logits rows differ from sequential-decode rows by
~0.09-0.19 (4-bit quant + different GEMM shapes) -> argmax flips on near-tie
positions over a full generation, so 'identical_to_mono' fails on some
prompts. This is a model property, not a harness bug: strict bit-lossless
requires a bf16 target or accepting a documented drift bound.
Emits JSON receipt rows: {prompt, arm, elapsed_s|null, rounds,
skipped_verifies, accepted, tokens_out, identical_to_mono}.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import mlx.core as mx
import numpy as np


def step(model, cache, ids):
    out = model(mx.array([ids]), cache=cache)
    logits = out[0] if isinstance(out, tuple) else out
    return logits[0]


def margins_of(row):
    v = np.asarray(row.tolist(), dtype=np.float64)
    p = np.exp(v - v.max()); p /= p.sum()
    t2 = np.partition(p, -2)[-2:]
    return int(np.argmax(v)), float(t2[1]), float(t2[1] - t2[0])


def run_arm(t_model, d_model, t_tok, pids, k, max_new, arm, floor, mcache):
    from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
    t_cache = make_prompt_cache(t_model)
    d_cache = make_prompt_cache(d_model) if d_model is not None else None
    t_row = step(t_model, t_cache, pids)[-1]
    d_row = step(d_model, d_cache, pids)[-1] if d_model is not None else None
    ids = list(pids)
    gen = 0
    rounds = 0
    skipped = 0
    accepted = 0
    t0 = time.perf_counter()
    while gen < max_new:
        if arm == "mono":
            nxt = int(np.argmax(np.asarray(t_row.tolist())))
            ids.append(nxt); gen += 1; rounds += 1
            t_row = step(t_model, t_cache, [nxt])[-1]
            continue
        # draft k proposals
        props, p1s = [], []
        for _ in range(k):
            am, p1, _ = margins_of(d_row)
            props.append(am); p1s.append(p1)
            d_row = step(d_model, d_cache, [am])[-1]
        if arm == "veto" and min(p1s) < floor:
            # DISABLE_SPEC: rewind all proposals, monolith step
            trim_prompt_cache(d_cache, k)
            skipped += 1
            nxt = int(np.argmax(np.asarray(t_row.tolist())))
            ids.append(nxt); gen += 1; rounds += 1
            t_row = step(t_model, t_cache, [nxt])[-1]
            d_row = step(d_model, d_cache, [nxt])[-1]
            continue
        # verify
        vrows = np.asarray(step(t_model, t_cache, props).tolist())
        allrows = np.vstack([np.asarray(t_row.tolist())[None, :], vrows])
        matched = 0
        while matched < k and int(np.argmax(allrows[matched])) == props[matched]:
            matched += 1
        nxt = int(np.argmax(allrows[matched]))
        ids.extend(props[:matched] + [nxt])
        gen += matched + 1
        accepted += matched
        rounds += 1
        if k - matched > 0:
            trim_prompt_cache(t_cache, k - matched)
            trim_prompt_cache(d_cache, k - matched)
        t_row = step(t_model, t_cache, [nxt])[-1]
        d_row = step(d_model, d_cache, [nxt])[-1]
    return {"elapsed_s": round(time.perf_counter() - t0, 3), "rounds": rounds,
            "skipped_verifies": skipped, "accepted": accepted,
            "tokens_out": gen, "out_ids": ids[len(pids):]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--floor", type=float, default=0.20)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--reps", type=int, default=1)
    args = ap.parse_args()

    from mlx_lm import load
    t_model, t_tok = load(args.target)[:2]
    d_model, _ = load(args.draft)[:2]
    prompts = [p.strip() for p in open(args.prompts) if p.strip()]

    order = ("mono", "spec", "veto", "veto", "spec", "mono")  # mirrored ABBA
    with open(args.out, "a") as fh:
        for pi, prompt in enumerate(prompts):
            pids = t_tok.encode(prompt)
            outs = {}
            for rep in range(args.reps):
                for arm in order:
                    r = run_arm(t_model, d_model, t_tok, pids, args.k,
                                args.max_new, arm, args.floor, None)
                    outs.setdefault(arm, []).append(r)
            # Full-sequence identity vs the mono rep in the same mirrored half;
            # a diverging rep's timing is refused (elapsed_s -> None).
            for arm in ("spec", "veto"):
                for i, r in enumerate(outs[arm]):
                    same = r["out_ids"] == outs["mono"][i]["out_ids"]
                    r["identical_to_mono"] = bool(same)
                    if not same:
                        r["elapsed_s"] = None
            med = lambda arm: round(statistics.median(
                r["elapsed_s"] for r in outs[arm] if r["elapsed_s"] is not None), 3) \
                if any(r["elapsed_s"] is not None for r in outs[arm]) else None
            rec = {"prompt_i": pi, "floor": args.floor, "k": args.k,
                   "arms": outs,
                   "median_elapsed_s": {a: med(a) for a in outs},
                   "delta_s": {"spec_vs_mono": (
                       round(med("spec") - med("mono"), 3)
                       if med("spec") is not None and med("mono") is not None else None),
                               "veto_vs_spec": (
                       round(med("veto") - med("spec"), 3)
                       if med("veto") is not None and med("spec") is not None else None)}}
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            print(f"{pi}: mono={med('mono')}s spec={med('spec')}s "
                  f"veto={med('veto')}s skipped={outs['veto'][0]['skipped_verifies']} "
                  f"lossless={outs['spec'][0].get('identical_to_mono')}", flush=True)


if __name__ == "__main__":
    main()
