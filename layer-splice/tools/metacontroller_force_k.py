#!/usr/bin/env python3
"""metacontroller_force_k.py — write an SPLM v1 blob that pins one action.

Exploration harness for the contextual-bandit metacontroller: a blob
whose only hidden unit gates on the candidate action's one-hot slot, so
the argmax policy deterministically selects action K every round while
the door still emits real trace episodes (features, step_ms, accepted).
Used to collect per-K reward data under identical live traffic.

  python3 tools/metacontroller_force_k.py --action 8 --out force-k8.bin
"""

import argparse

import numpy as np

from metacontroller_splm import save, load, forward

N_FEATURES = 8   # trace.N_FEATURES raw feature slots
N_ACTIONS = 16   # metacontroller.zig N_ACTIONS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert 0 <= a.action < N_ACTIONS
    w1 = np.zeros((1, N_FEATURES + N_ACTIONS), dtype=np.float32)
    w1[0, N_FEATURES + a.action] = 1.0
    save(a.out, w1, np.zeros(1, np.float32),
         np.array([[10.0]], np.float32), np.zeros(1, np.float32))
    m = load(a.out)
    for act in range(N_ACTIONS):
        x = np.zeros(N_FEATURES + N_ACTIONS, dtype=np.float32)
        x[N_FEATURES + act] = 1.0
        sc = forward(m, x)[0]
        assert (sc > 0) == (act == a.action), (act, sc)
    print(f"{a.out}: pins action {a.action} (in_dim={m['in_dim']})")


if __name__ == "__main__":
    main()
