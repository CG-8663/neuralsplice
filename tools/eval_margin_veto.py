#!/usr/bin/env python3
"""Owner C live-margin veto evaluation (reproducible receipt).

Loads layer-splice/receipts/margin-live-qwen3.jsonl (real strictly-lossless
draft+verify capture: Qwen3-0.6B -> Qwen3-4B on Studio ANE path), trains a
logistic cost-veto on the first prompts' rounds, calibrates the veto
threshold on TRAIN at the point maximizing avoided-net-of-wrong vetoes,
then scores held-out prompts. Receipt JSON is emitted verbatim by this
harness (agent CHANGES on #5 - no hand-entered numbers).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "layer-splice" / "receipts" / "margin-live-qwen3.jsonl"


def feats(doc):
    """Per-round features from the capture itself:
    [p1_mean, p1_min, gap_mean, offered_norm, prev_matched_frac, zero_run]."""
    X, y = [], []
    prev, run = 1.0, 0
    for r in doc["rounds"]:
        p1 = [m[0] for m in r["margins"]]
        gap = [m[1] for m in r["margins"]]
        X.append([float(np.mean(p1)), float(min(p1)), float(np.mean(gap)),
                  r["offered"] / 4.0, prev, min(run, 8) / 8.0])
        y.append(1.0 if r["matched"] == 0 else 0.0)
        prev = r["matched"] / max(1, r["offered"])
        run = run + 1 if r["matched"] == 0 else 0
    return np.array(X), np.array(y)


def train_logreg(X, y, epochs=1500, seed=7):
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.01, X.shape[1])
    b = 0.0
    for _ in range(epochs):
        z = X @ W + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))
        g = X.T @ (p - y) / len(y)
        W -= 0.5 * g
        b -= 0.5 * float((p - y).mean())
    return W, b


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))


def main():
    t0 = time.time()
    docs = [json.loads(l) for l in open(SRC)]
    tr = np.concatenate([feats(d)[0] for d in docs[:3]])
    ty = np.concatenate([feats(d)[1] for d in docs[:3]])
    va = np.concatenate([feats(d)[0] for d in docs[3:]])
    vy = np.concatenate([feats(d)[1] for d in docs[3:]])
    W, b = train_logreg(tr, ty)
    pt = sigmoid(tr @ W + b)
    lt = ty >= 0.5
    best_th, best_net = 0.80, -1
    for th in np.arange(0.50, 0.98, 0.01):
        fire = pt >= th
        net = int((fire & (lt == 1)).sum()) - int((fire & (lt == 0)).sum())
        if net > best_net:
            best_th, best_net = float(th), net
    pv = sigmoid(va @ W + b)
    lv = vy >= 0.5
    fire = pv >= best_th
    avoided = int((fire & (lv == 1)).sum())
    wrong = int((fire & (lv == 0)).sum())
    lm = va[lv == 1][:, 0]; wm = va[lv == 0][:, 0]
    out = {
        "harness": "tools/eval_margin_veto.py",
        "source": str(SRC.relative_to(ROOT)),
        "pair": "Qwen3-0.6B-4bit draft -> Qwen3-4B-4bit target (strictly lossless)",
        "rounds": {"train": int(len(ty)), "val": int(len(vy)),
                   "val_lose_rate": round(float(vy.mean()), 3)},
        "margin_sep": {"p1_lose": round(float(lm.mean()), 3),
                       "p1_win": round(float(wm.mean()), 3),
                       "gap_lose": round(float(va[lv == 1][:, 2].mean()), 3),
                       "gap_win": round(float(va[lv == 0][:, 2].mean()), 3)},
        "calibrated_thr": best_th,
        "avoided_losing_rounds": avoided,
        "wrong_veto_winners": wrong,
        "net_bypass": avoided - wrong,
        "verdict": ("positive round-level bypass on live margins"
                    if avoided - wrong > 0 else "no winning operating point"),
        "caveats": [
            "small plain-KV pair stands in for the 27B/Qwen4 target "
            "(hybrid ArraysCache non-trimmable; 0.32.1.dev spec path broken)",
            "round-level bypass is directional, not a wall-clock ABBA win",
        ],
        "elapsed_s": round(time.time() - t0, 1),
    }
    dest = ROOT / "layer-splice" / "receipts" / "margin-veto-eval.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=None))
    print("receipt:", dest)


if __name__ == "__main__":
    sys.exit(main())
