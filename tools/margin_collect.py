#!/usr/bin/env python3
"""Owner C live margin collection: manual mlx-lm draft+verify (KV-cached).

Strictly lossless - emitted ids are always the TARGET's own greedy tokens.
Per round:
 1. Draft proposes k tokens greedily from its own cache; per-proposal
    margins = (argmax prob, top1-top2 gap).
 2. Target verifies all proposals in one cached forward (last committed
    token + proposals); keeps the matched prefix + its own next token.
 3. Target cache trims the rejected tail (plain KV = trimmable; hybrid
    ArraysCache is NOT - never point this at a hybrid checkpoint).
 4. Draft cache advances on exactly the committed tokens.
Emits conductor-capture JSONL rows with a 'margins' array per round.
"""
from __future__ import annotations

import argparse
import json
import time

import mlx.core as mx
import numpy as np


def step(model, cache, ids):
    """One cached forward on `ids`; returns logits rows (S, V)."""
    out = model(mx.array([ids]), cache=cache)
    logits = out[0] if isinstance(out, tuple) else out
    return logits[0]


def last_step(model, cache, ids):
    return step(model, cache, ids)[-1]


def margins_of(row):
    v = np.asarray(row.tolist(), dtype=np.float64)
    p = np.exp(v - v.max()); p /= p.sum()
    t2 = np.partition(p, -2)[-2:]
    return int(np.argmax(v)), round(float(t2[1]), 5), round(float(t2[1] - t2[0]), 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--max-rounds", type=int, default=10**9)
    args = ap.parse_args()

    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

    t_model, t_tok = load(args.target)[:2]
    d_model, d_tok = load(args.draft)[:2]
    prompts = [p.strip() for p in open(args.prompts) if p.strip()]

    with open(args.out, "a") as fh:
        for pname, prompt in enumerate(prompts):
            t0 = time.time()
            pids = t_tok.encode(prompt)
            t_cache = make_prompt_cache(t_model)
            d_cache = make_prompt_cache(d_model)
            step(t_model, t_cache, pids)
            step(d_model, d_cache, pids)
            ids = list(pids)
            rounds = []
            gen = 0
            while gen < args.max_new and len(rounds) < args.max_rounds:
                # 1. draft proposes k tokens
                props, margs = [], []
                d_row = last_step(d_model, d_cache, [ids[-1]])
                for _ in range(args.k):
                    am, p1, m12 = margins_of(d_row)
                    props.append(am); margs.append([p1, m12])
                    d_row = last_step(d_model, d_cache, [am])
                # 2. target verifies: feed last committed + proposals
                vrows = np.asarray(step(t_model, t_cache, [ids[-1]] + props).tolist())  # (k+1, vocab)
                # vrows[i] = logits predicting token after position i
                matched = 0
                for i in range(len(props)):
                    if i == 0:
                        # first proposal must equal target argmax after last
                        tgt_am = int(np.argmax(vrows[0]))
                    else:
                        tgt_am = int(np.argmax(vrows[i]))
                    if tgt_am == props[i]:
                        matched += 1
                    else:
                        break
                # accepted = matched proposals + target's own next token
                nxt = int(np.argmax(vrows[matched]))
                committed = props[:matched] + [nxt]
                ids.extend(committed)
                gen += len(committed)
                # 3. trim target cache's rejected tail: fed k+1, kept matched+1
                if len(props) - matched > 0:
                    trim_prompt_cache(t_cache, len(props) - matched)
                # 4. draft cache: it already consumed all k proposals;
                #    rewind rejected, then feed the committed suffix
                if len(props) - matched > 0:
                    trim_prompt_cache(d_cache, len(props) - matched)
                # only the target's correction token is new to the draft cache
                step(d_model, d_cache, [nxt])

                hist = [r["matched"] / max(1, r["offered"]) for r in rounds[-8:]]
                hist.append(matched / args.k)
                f = [round(len(ids) / 8192.0, 6), float(args.k), float(np.mean(hist)),
                     float(np.mean([m[1] for m in margs])), 1.2, 0.2, 1.0, 0.05]
                rounds.append({"accepted": len(committed), "matched": matched,
                               "offered": args.k, "f": f, "margins": margs,
                               "loss": 1.0 if matched == 0 else 0.0})
            loses = sum(1 for r in rounds if r["matched"] == 0)
            rec = {"name": f"margin:{pname}", "prompt": prompt[:120],
                   "prompt_tokens": len(pids), "token_ids": ids,
                   "rounds": rounds, "elapsed_s": round(time.time() - t0, 1)}
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            print(f"{pname}: {len(rounds)} rounds {loses} losing {rec['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
