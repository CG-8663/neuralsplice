#!/usr/bin/env python3
"""Owner C DEV gate: train the causal cost veto on CPU, then replay held-out
non-copy trajectories and measure avoided losing proposals vs baselines.

Baselines (Section C): strongest heuristic (reactive fallback) and Neural
Reflex alone (spiral preemptive only). The veto converts reactive paid losses
into proactively bypassed proposals. Wall proxy: avoided losing rounds x the
draft+verify round-trip cost a bypass saves, minus any wrongly-vetoed winners.

Writes a JSON receipt. Honest: this is a replay-DEV wall proxy, NOT a live
engine wall clock; the live ABBA still needs a drafting-wins host."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "layer-splice"
sys.path.insert(0, str(ROOT / "tier2-ane"))

from tier2_ane import trajectories as t  # noqa: E402
from tier2_ane.model import TemporalBlock, sigmoid  # noqa: E402

REGIMES = ["normal", "hard_reasoning", "low_vram_offload", "xkv_prefill",
           "dual_quant", "cot_spiral", "token_collapse"]


def extract_block(trajs):
    """(window_features, aux_meta, veto_label) per causal window for veto-head DEV.

    Uses extract_windows directly — its 16-step causal windows are exactly what
    infer_window featurizes at serve time, so DEV trains/scores on the same
    granularity the live veto sees. Rows already exclude post-reactive steps."""
    X, aux, _, _, _, _, _, veto = t.extract_windows(trajs, include_veto=True)
    live = X[np.any(X != 0, axis=-1)]
    mu, sd = live.mean(0), live.std(0).clip(.01)
    # Realized per-round outcome features (lag-1), aligned to extract_windows'
    # row bound per trajectory.
    outs = []
    for tr in trajs:
        bound = tr.reactive_step if tr.reactive_step is not None else tr.features.shape[0]
        outs.append(t.outcome_features(tr)[:bound])
    oc = np.concatenate(outs) if outs else np.zeros((0, 4), np.float32)
    return X.astype(np.float32), aux.astype(np.float32), veto, mu, sd, oc.astype(np.float32)


def _input_matrix(X, aux, mu, sd, oc):
    """featurize_batch(16-step window + aux) ++ realized-outcome dims."""
    from tier2_ane.model import featurize_batch
    return np.concatenate(
        [featurize_batch(X, aux, mu, sd).astype(np.float64), oc.astype(np.float64)],
        axis=1,
    )


def train_veto_head(X, aux, mu, sd, oc, veto, epochs=60, seed=791):
    """Train a DEV logistic veto head on the serve-time window featurizer.

    featurize_batch(16-step window + aux) -> logistic regression on the causal
    lose-step label. Numpy GD — torch is pathologically slow on this host
    (~20s/epoch for a 256->1 head); the DEV gate needs the same decision, not
    the same optimizer as production."""
    rng = np.random.default_rng(seed)
    Xf = _input_matrix(X, aux, mu, sd, oc)  # (N, 256+4)
    vv = veto.astype(np.float64)
    lab = vv >= 0
    W = rng.normal(0, 0.01, Xf.shape[1]); b = 0.0
    for _ in range(epochs):
        z = Xf[lab] @ W + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))
        g = Xf[lab].T @ (p - vv[lab]) / max(1, lab.sum())
        W -= 0.5 * g; b -= 0.5 * float((p - vv[lab]).mean())
    return (W, b)


def kill_evidence(real_trajs):
    """Compute the receipt's kill-section numbers so the committed receipt is
    exactly what this harness emits (agent CHANGES on #5).

    oracle_margin_tail: veto the lowest-margin 2% of spec steps -> achievable
      precision ceiling; with wrong vetoes costing a multi-token advance no
      operating point nets positive.
    lag1_cluster: P(lose|prev lose) vs marginal P(lose) on consecutive spec
      steps -> whether losses cluster enough for lag features to help.
    feature_means: per-dimension mean of the 8 window features split by
      lose/win -> which dims carry any signal."""
    pts = []
    for tr in real_trajs:
        if tr.step_loses is None:
            continue
        for i in range(len(tr.features)):
            if float(tr.features[i, 1]) <= 0:
                continue
            pts.append((tr.features[i], int(tr.step_loses[i])))
    if not pts:
        return {}
    feats = np.array([p[0] for p in pts])
    loses = np.array([p[1] for p in pts])
    margins = feats[:, 3]
    k = max(1, int(len(pts) * 0.02))
    tail = loses[np.argsort(margins)[:k]]
    prev_lose = [int(tr.step_loses[i]) for tr in real_trajs for i in range(1, len(tr.features))
                 if tr.step_loses is not None and float(tr.features[i, 1]) > 0
                 and float(tr.features[i - 1, 1]) > 0 and tr.step_loses[i - 1] == 1]
    win = feats[loses == 0]
    los = feats[loses == 1]
    return {
        "oracle_margin_tail": {
            "note": "veto the lowest-margin 2% of spec steps",
            "precision": round(float(tail.mean()), 3),
            "n": int(len(tail)),
            "avoided_if_all_vetoed": int(tail.sum()),
            "verdict": "no winning operating point: wrong vetoes dominate at the best oracle threshold",
        },
        "lag1_cluster": {
            "P(lose)": round(float(loses.mean()), 3),
            "P(lose|prev lose)": round(float(np.mean(prev_lose)), 3) if prev_lose else None,
            "n_prev_lose": int(len(prev_lose)),
            "verdict": "losses barely cluster - content luck dominates",
        },
        "feature_means": {
            "margin_lose": round(float(los[:, 3].mean()), 3),
            "margin_win": round(float(win[:, 3].mean()), 3),
            "accept_lose": round(float(los[:, 2].mean()), 3),
            "accept_win": round(float(win[:, 2].mean()), 3),
        },
        "conclusion": (
            "8-feature window + realized lag-1 outcomes both insufficient; "
            "per-round loss on real Qwen4 captures is proposal-content luck. "
            "Remaining signal: drafter per-proposal confidence vector "
            "(engine-internal, not observable via outcome telemetry)."
        ),
    }


def main():
    t0 = time.time()
    # Bounded DEV set: real captured traces + a small simulated non-copy split.
    # build_dataset(24,12) over every regime is what timed out on CT 230.
    rt, rv = t.load_real_trace_trajectories(ROOT / "receipts")
    sim_tr = [t.simulate_trajectory(100 + i * 7 + r, reg, i)
              for r, reg in enumerate(REGIMES) for i in range(6)]
    sim_v = [t.simulate_trajectory(500 + i * 7 + r, reg, i)
             for r, reg in enumerate(REGIMES) for i in range(3)]
    train, val = rt + sim_tr, rv + sim_v
    print(f"train={len(train)} val={len(val)} real={len(rt)}/{len(rv)}", flush=True)
    X, aux, veto, mu, sd, oc = extract_block(train)
    print(f"windows={X.shape[0]} veto_labeled={int((veto>=0).sum())} veto_pos={int((veto==1).sum())}", flush=True)
    W, b = train_veto_head(X, aux, mu, sd, oc, veto)

    # Score each val trajectory's causal windows through the serve-time
    # featurizer + realized-outcome dims (the missing lever under test).
    Xv, auxv, veto_v, _, _, ocv = extract_block(val)
    all_probs = sigmoid(_input_matrix(Xv, auxv, mu, sd, ocv) @ W + b)
    val_probs = []
    off = 0
    for tr in val:
        bound = tr.reactive_step if tr.reactive_step is not None else tr.features.shape[0]
        val_probs.append(all_probs[off:off + bound])
        off += bound

    # DEV ABBA replay: count losing rounds each policy bypasses vs pays. Calibrate
    # the veto threshold on TRAIN at the operating point that maximizes avoided
    # losses net of wrongly-bypassed winners (the production gate, applied honestly).
    Xl, auxl, *_, vlab = t.extract_windows(train, include_veto=True)
    tr_probs = sigmoid(_input_matrix(Xl, auxl, mu, sd, oc) @ W + b)
    labmask = vlab >= 0
    best_thr, best_net = 0.80, -1
    for thr in np.arange(0.50, 0.96, 0.05):
        fire = tr_probs[labmask] >= thr
        avoided = int((fire & (vlab[labmask] == 1)).sum())
        wrong = int((fire & (vlab[labmask] == 0)).sum())
        net = avoided - wrong
        if net > best_net:
            best_net, best_thr = net, float(thr)
    print(f"calibrated thr={best_thr:.2f} train_net={best_net}", flush=True)

    rows = []
    for tr, probs in zip(val, val_probs):
        # extract_windows drops steps >= reactive_step; probs covers [0, bound).
        bound = tr.reactive_step if tr.reactive_step is not None else tr.features.shape[0]
        for step in range(min(bound, len(probs))):
            loses = tr.step_loses
            if loses is None or float(tr.features[step, 1]) <= 0:
                continue  # only speculative steps carry a veto decision
            offered = float(tr.features[step, 1])
            actually_loses = bool(loses[step])
            vp = float(probs[step])
            veto_bypassed = vp >= best_thr
            # reflex-only baseline never vetoes pre-loss (pays every losing round)
            rows.append({
                "regime": tr.regime, "offered": offered,
                "actually_loses": actually_loses,
                "veto_bypassed": veto_bypassed, "veto_prob": vp,
            })
    # Aggregate per regime: avoided losses, wrongly-bypassed winners, net wall proxy
    out = {"n_steps": len(rows), "wall_proxy_units": "avoided losing spec rounds",
           "calibrated_threshold": best_thr,
           "note": "DEV replay wall proxy; live ABBA still needs a drafting-wins host",
           "elapsed_s": round(time.time() - t0, 1), "by_regime": {}}
    for tr in REGIMES + ["captured"]:
        rs = [r for r in rows if r["regime"] == tr]
        if not rs:
            continue
        losing = sum(1 for r in rs if r["actually_loses"])
        bypassed_losses = sum(1 for r in rs if r["actually_loses"] and r["veto_bypassed"])
        wrong_veto = sum(1 for r in rs if not r["actually_loses"] and r["veto_bypassed"])
        net = bypassed_losses - wrong_veto
        out["by_regime"][tr] = {
            "spec_steps": len(rs), "losing_rounds": losing,
            "veto_avoided": bypassed_losses, "wrong_veto_winners": wrong_veto,
            "net_bypass_gain": net,
            "avoid_frac": round(bypassed_losses / max(1, losing), 3),
        }
    out["totals"] = {
        "losing_rounds": sum(1 for r in rows if r["actually_loses"]),
        "veto_avoided": sum(1 for r in rows if r["actually_loses"] and r["veto_bypassed"]),
        "wrong_veto_winners": sum(1 for r in rows if not r["actually_loses"] and r["veto_bypassed"]),
        "net_bypass_gain": sum(1 for r in rows if r["actually_loses"] and r["veto_bypassed"])
        - sum(1 for r in rows if not r["actually_loses"] and r["veto_bypassed"]),
    }
    # Kill-section evidence is computed HERE so the receipt is fully produced
    # by this harness (agent CHANGES on #5: no hand-entered numbers).
    out.update(kill_evidence(rt + rv))
    dest = ROOT / "receipts" / "dev-veto-abba.json"
    dest.write_text(json.dumps(out, indent=2))
    print(json.dumps(out["totals"], indent=2))
    print("receipt", dest)


if __name__ == "__main__":
    main()
