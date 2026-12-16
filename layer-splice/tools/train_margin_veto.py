#!/usr/bin/env python3
"""Train the Tier-2 margin veto from --veto-log JSONL records.

Each logged spec round carries the pre-round feature vector (the exact
input MarginVeto.decide sees) plus the round's measured wall time and
emitted count. A round is labelled losing when it cost more than the
monolith would have for the same emitted tokens:

    loss = t_round_ms > emitted * mono_ms

The veto learns p(loss | features) via numpy-only logistic regression.
The decision threshold is swept on the logit to maximize predicted net
saving per round:

    saving_i = vetoed_i * (t_round_i - emitted_i * mono_ms)

i.e. vetoing a losing round banks its excess cost; vetoing a winning
round forfeits its gain, so the sweep prices both directions on the
same measured ground truth.

Usage:
    train_margin_veto.py --rounds calib/*.jsonl --mono-ms 55.2 \
        --out veto.json
"""
import argparse
import json
import os
import sys

import numpy as np

FEATS = ["has_hist", "ema_match", "streak_rej", "streak_acc",
         "last_match_frac", "last_gap_mean", "last_gap_min",
         "veto_run"]


def load_rounds(paths, mono_ms):
    rows = []
    for p in paths:
        if ":" in p and not os.path.exists(p):
            p, ms = p.rsplit(":", 1)
            ms = float(ms)
        else:
            ms = mono_ms
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    r["_mono_ms"] = ms
                    r["_file"] = p
                    rows.append(r)
    # probe mono steps give live in-window mono cost per file
    probe_med = {}
    for p in {r["_file"] for r in rows}:
        probes = [r["t_round_ms"] for r in rows
                  if r.get("_file") == p and r.get("probe")]
        if probes:
            probe_med[p] = float(np.median(probes))
    for r in rows:
        if r["_file"] in probe_med:
            r["_mono_ms"] = probe_med[r["_file"]]
        assert r["_mono_ms"] is not None, \
            f"{r['_file']}: no mono_ms given and no probe rounds"
    out = [r for r in rows if not r.get("mono")]
    print(f"probe mono_ms per file: "
          f"{ {os.path.basename(p): round(v,1) for p,v in probe_med.items()} }",
          file=sys.stderr)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", nargs="+", required=True,
                    help="round JSONL paths, each as path:mono_ms where "
                    "mono_ms is the paired g13c arm's ms/token on the "
                    "same host and session")
    ap.add_argument("--mono-ms", type=float, default=None,
                    help="single ms/token applied to all round files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--label", choices=["wallclock", "structural",
                                        "probe"],
                    default="probe",
                    help="probe (default): mono_ms per file is the "
                    "median t_round_ms of its probe=true records, "
                    "measured in-window; wallclock uses the paired "
                    "path:mono_ms; structural labels by emitted < "
                    "per-file median verify cost in mono units")
    args = ap.parse_args()

    rows = load_rounds(args.rounds, args.mono_ms)
    if len(rows) < 20:
        sys.exit(f"only {len(rows)} spec rounds logged; need >= 20")

    X = np.array([r["feats"] for r in rows], dtype=np.float64)
    t = np.array([r["t_round_ms"] for r in rows], dtype=np.float64)
    e = np.array([r["emitted"] for r in rows], dtype=np.float64)
    mm = np.array([r["_mono_ms"] for r in rows], dtype=np.float64)
    if args.label == "structural":
        # per-file verify+commit cost in mono units: median over that
        # file's rounds of (t_round - t_draft) / mono_ms
        alpha = np.zeros(len(rows))
        last_file = None
        med = 1.0
        for i, r in enumerate(rows):
            f = r.get("_file", id(r))
            if f != last_file:
                same = [x for x in rows if x.get("_file") == f]
                med = float(np.median(
                    [(x["t_round_ms"] - x.get("t_draft_ms", 0.0))
                     / x["_mono_ms"] for x in same]))
                last_file = f
            alpha[i] = med
        y = (e < alpha).astype(np.float64)
    else:
        alpha = np.ones(len(rows))
        y = (t > e * mm).astype(np.float64)

    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    w = np.zeros(Xs.shape[1])
    b = float(np.log(y.mean() / (1 - y.mean() + 1e-9) + 1e-9))
    for _ in range(args.iters):
        p = 1 / (1 + np.exp(-(Xs @ w + b)))
        g = p - y
        w -= args.lr * (Xs.T @ g) / len(y)
        b -= args.lr * g.mean()

    # fold standardization back so runtime does a plain w.x + b
    w_raw = w / sd
    b_raw = b - float((w * mu / sd).sum())

    # threshold sweep: maximize predicted net saving per round
    z = X @ w_raw + b_raw
    excess = t - e * mm  # >0 on losing rounds (wall-clock ground truth)
    cands = np.quantile(z, np.linspace(0.02, 0.98, 97))
    best = None
    for thr in cands:
        pred = z >= thr
        saved = float(excess[pred].sum())
        if best is None or saved > best[1]:
            best = (float(thr), saved, int(pred.sum()))
    thr, saved_ms, n_veto = best

    acc = ((z >= thr).astype(np.float64) == y).mean()
    tp = float(((z >= thr) & (y == 1)).sum())
    prec = tp / max(1.0, float((z >= thr).sum()))
    rec = tp / max(1.0, float(y.sum()))
    out = {
        "version": 1,
        "type": "margin-veto-logreg",
        "feats": FEATS,
        "w": [float(x) for x in w_raw],
        "b": b_raw,
        "thr": thr,
        "calib": {
            "n_rounds": len(rows),
            "lose_rate": round(float(y.mean()), 4),
            "label": args.label,
            "alpha_verify_cost_mono_units": sorted(
                set(round(float(a), 3) for a in alpha)),
            "mono_ms": sorted(set(float(m) for m in mm)),
            "pred_veto_rate": round(n_veto / len(rows), 4),
            "pred_saved_ms_per_prompt": round(saved_ms, 1),
            "acc": round(float(acc), 4),
            "prec": round(prec, 4),
            "rec": round(rec, 4),
        },
    }
    # Replace whole: a gate must never load half of a save.
    tmp = args.out + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(out, f, indent=2)
            f.write("\n")
        os.replace(tmp, args.out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    print(json.dumps(out["calib"], indent=2))


if __name__ == "__main__":
    main()
