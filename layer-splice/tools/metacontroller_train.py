#!/usr/bin/env python3
"""metacontroller_train.py — offline trainer for the Splice metacontroller.

Reads trace episodes emitted by splice-core/src/trace.zig (JSONL, one
episode per line: {"f":[8 floats],"action_id":N,"accepted":N,
"step_ms":F,"parity_ok":B,"coherence_ok":B}) and fits a tiny contextual
bandit as a 2-layer MLP reward model:

    input  = features[8] concat one_hot(action_id)[n_actions]
    hidden = relu(W1 @ input + b1)          (hidden_dim, default 32)
    score  = W2 @ hidden + b2               (scalar reward estimate)

Per-episode reward:

    net_tok_s      = 1000 * accepted_tokens / step_ms
    wasted_ms      = step_ms * max(0, 1 - matched / max(1, offered))
                     (offered = actual current draft width; 0 -> no waste)
    anomaly        = (1 - parity_ok) + (1 - coherence_ok)
    reward         = net_tok_s - lambda_reject*wasted_ms
                              - lambda_coherence*anomaly*anom_scale

    wasted_ms double-charges speculation cost: net_tok_s already
    divides by the same step_ms, so lambda_reject > 0 distorts the
    optimum toward monolith on workloads where spec wins (observed on
    the 32B multi-K trace). Keep it 0 unless the gate objective moves
    off raw throughput.

Training minimizes MSE(predicted, reward) on observed (context, action)
pairs — a regression bandit. At serve time the controller scores every
candidate action and takes argmax. Export is the versioned SPLM blob
(`SPLM` magic, f32 or f16 weights); feature normalization (mean/std over
the 8 raw features) is baked into the blob so the Zig forward pass needs
no sidecar data.

Usage:
    metacontroller_train.py --episodes trace.jsonl --out model.splm \
        [--actions N] [--hidden 32] [--epochs 200] [--lr 1e-2] \
        [--lambda-reject 0.5] [--lambda-coherence 10] [--f16]
"""

import argparse
import json

import numpy as np

from metacontroller_splm import save as splm_save, forward as splm_forward

N_FEATURES = 8
ANOM_SCALE = 25.0  # anomaly count -> ms-equivalent scale inside reward


def load_episodes(path):
    eps = []
    with open(path) as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                f8 = np.asarray(d["f"], dtype=np.float32)
                if f8.shape != (N_FEATURES,):
                    raise ValueError("f must have 8 elements")
                eps.append(
                    (f8, int(d["action_id"]), float(d["step_ms"]),
                     int(d["accepted"]), int(d["parity_ok"]), int(d["coherence_ok"]),
                     d.get("offered"), d.get("matched"))
                )
            except (KeyError, ValueError, TypeError) as e:
                raise SystemExit(f"{path}:{ln}: bad episode: {e}")
    if not eps:
        raise SystemExit(f"{path}: no episodes")
    return eps


def rewards(eps, lambda_reject, lambda_coherence):
    r = np.empty(len(eps), dtype=np.float32)
    for i, (_, action, step_ms, acc, pok, cok, *counts) in enumerate(eps):
        step_ms = max(step_ms, 1e-3)
        net_tok_s = 1000.0 * acc / step_ms
        # Legacy JSONL has no actual counts; use nominal action width, never lagged f[1].
        k, matched = counts or (None, None)
        if k is None:
            k = {13: 4, 14: 6, 15: 4}.get(action, action)
        if matched is None:
            matched = max(0, acc - 1)
        wasted = step_ms * max(0.0, 1.0 - matched / k) if k else 0.0
        anomaly = (1 - pok) + (1 - cok)
        r[i] = net_tok_s - lambda_reject * wasted - lambda_coherence * anomaly * ANOM_SCALE
    return r


def design(eps, n_actions):
    X = np.zeros((len(eps), N_FEATURES + n_actions), dtype=np.float32)
    X[:, :N_FEATURES] = np.stack([e[0] for e in eps])
    for i, e in enumerate(eps):
        X[i, N_FEATURES + e[1]] = 1.0
    return X


def train(X, y, hidden_dim, epochs, lr, seed=0):
    rng = np.random.default_rng(seed)
    n, din = X.shape
    center, scale = y.mean(), max(y.std(), 1.0)
    y = (y - center) / scale
    l2 = 1e-4
    W1 = rng.normal(0, np.sqrt(2.0 / din), (hidden_dim, din)).astype(np.float32)
    b1 = np.zeros(hidden_dim, np.float32)
    W2 = rng.normal(0, np.sqrt(2.0 / hidden_dim), (1, hidden_dim)).astype(np.float32)
    b2 = np.zeros(1, np.float32)
    for _ in range(epochs):
        h = np.maximum(X @ W1.T + b1, 0.0)
        pred = (h @ W2.T + b2).ravel()
        err = pred - y
        dW2 = (err[:, None] * h).mean(0, keepdims=True)
        db2 = np.array([err.mean()], np.float32)
        dh = (err[:, None] * W2)
        dh[h <= 0] = 0
        dW1 = (dh.T @ X) / n
        db1 = dh.mean(0)
        W2 -= lr * (dW2 + l2 * W2)
        b2 -= lr * db2
        W1 -= lr * (dW1 + l2 * W1)
        b1 -= lr * db1
    return W1, b1, W2 * scale, b2 * scale + center


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--episodes", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--actions", type=int, default=0,
                   help="action-id space size; default = max seen + 1")
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--lambda-reject", type=float, default=0.0)
    p.add_argument("--lambda-coherence", type=float, default=10.0)
    p.add_argument("--f16", action="store_true", help="export f16 weights")
    p.add_argument("--no-action-mask", action="store_true",
                   help="do not stamp the oracle-coverage mask into the blob "
                        "(default ON: the serve argmax stays inside covered "
                        "actions; opt out only for controlled extrapolation tests)")
    a = p.parse_args(argv)

    eps = load_episodes(a.episodes)
    n_actions = a.actions or max(e[1] for e in eps) + 1
    y = rewards(eps, a.lambda_reject, a.lambda_coherence)
    raw = np.stack([e[0] for e in eps])
    mean, std = raw.mean(0).astype(np.float32), raw.std(0).astype(np.float32)

    X = design(eps, n_actions)
    Xn = X.copy()
    Xn[:, :N_FEATURES] = (Xn[:, :N_FEATURES] - mean) / np.where(std == 0, 1.0, std)

    W1, b1, W2, b2 = train(Xn, y, a.hidden, a.epochs, a.lr)
    # Oracle coverage: the serve-time argmax is confined to actions the
    # episodes actually exercised - uncovered actions are pure extrapolation
    # (the Gap-1 learned-arm collapse). Written into the blob header.
    covered = 0
    for e in eps:
        covered |= 1 << e[1]
    splm_save(
        a.out, W1, b1, W2, b2,
        raw_feat_dim=N_FEATURES, mean=mean, std=std,
        dtype=np.float16 if a.f16 else np.float32,
        action_mask=None if a.no_action_mask else covered,
    )

    # sanity: reload + argmax policy quality report; picks are confined to
    # covered actions exactly as the Zig argmax enforces at serve time.
    from metacontroller_splm import load as splm_load
    m = splm_load(a.out)
    assert m["in_dim"] == N_FEATURES + n_actions
    assert m["action_mask"] == (None if a.no_action_mask else covered)
    picked = []
    for e in eps:
        scores = []
        for act in range(n_actions):
            if a.no_action_mask or (covered >> act) & 1:
                x = np.concatenate([e[0], np.eye(1, n_actions, act, dtype=np.float32).ravel()])
                scores.append((splm_forward(m, x)[0], act))
        picked.append(max(scores)[1])
    print(f"covered_actions={[a for a in range(n_actions) if (covered >> a) & 1]}"
          f"{' (mask OFF)' if a.no_action_mask else ''}")
    print(f"episodes={len(eps)} actions={n_actions} hidden={a.hidden} "
          f"reward_mean={y.mean():.3f} train_mse={float(np.mean((np.array([splm_forward(m, np.concatenate([e[0], np.eye(1, n_actions, e[1], dtype=np.float32).ravel()]))[0] for e in eps]) - y) ** 2)):.4f}")
    print(f"wrote {a.out} (policy picks: {dict(zip(*np.unique(picked, return_counts=True)))})")


if __name__ == "__main__":
    main()
