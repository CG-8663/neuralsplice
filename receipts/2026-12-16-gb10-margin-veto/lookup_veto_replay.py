"""Lookup-veto lab: replay the no-drafter lookup controller on exact greedy streams.

The shipped policy (splice-core decideOnline, no drafter) drafts K=3 on every 5-token suffix
match while lookup rounds pay on average. This lab scores each candidate round from evidence
available before the round and lets a learned gate veto it or pick its depth.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

NS = Path(__file__).resolve().parents[2]
R = NS / "receipts"
LR = NS / "layer-splice/receipts"
Q4 = R / "2026-12-14-rtx5060ti-qwen4-split-verify"


def _jsonl(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def panel(ref, rows):
    """5060 Ti panels: reference prompt ids + one full stream per prompt (all legs identical)."""
    ref = json.load(open(ref))
    out = {}
    for r in json.load(open(rows)):
        ids = r.get("ids")
        if not ids or r["prompt"] in out:
            continue
        want = ref[r["prompt"]]["reference_ids"]
        # stop where stock stops, as the driver does with --stop-on-eog
        ids = ids[:len(want)] if want[-1:] != ids[len(want) - 1:len(want)] else ids
        if ids:
            out[r["prompt"]] = (ref[r["prompt"]]["prompt_ids"], ids)
    return out


def dev():
    return panel(Q4 / "panel3-reference.json", Q4 / "panel3-rows.json")


def heldout():
    return panel(Q4 / "heldout-reference.json", Q4 / "heldout-rows.json")


def train():
    """Every other committed stream with prompt ids. Keyed by source:prompt; duplicates dropped."""
    out = {}

    def add(src, prompt, ids):
        if prompt and ids and len(ids) >= 16:
            key = (tuple(prompt), tuple(ids))
            if key not in out:
                out[key] = f"{src}:{len(out)}"

    for r in _jsonl(LR / "2026-12-14-qwen4-split-verify/dev.jsonl"):
        add("q4sv", r.get("input_ids"), r.get("token_ids"))
    for r in json.load(open(R / "2026-12-14-gap1b-frozen3-5090/frozen3.json")):
        if r["arm"] == "natorig" and not r["error"]:
            add("frozen3", r.get("input_ids"), r.get("token_ids"))
    return {name: (list(p), list(s)) for (p, s), name in out.items()}



MONO = 9.2
VER = {2: 13.6, 3: 17.0, 4: 21.5}
SWITCH = 3.5
RING_TAX = 1.008
K = 3
N = 5
FEATS = ["bias", "match_len", "in_prompt", "agree", "n_occ", "ema_acc", "zero_run", "last_m", "recency", "run_len"]


def evidence(hist, n_prompt, n=N):
    """The suffix match the driver would draft from, and what is known about it before the round."""
    if len(hist) <= n:
        return None
    pat = hist[-n:]
    last = None
    occ = []
    for i in range(len(hist) - 1 - n, -1, -1):
        if hist[i:i + n] == pat:
            if last is None:
                last = i
            occ.append(i)
            if len(occ) == 8:
                break
    if last is None:
        return None
    cont = hist[last + n:]
    # how far back the two contexts agree
    length = n
    while length < 32 and last - (length - n) - 1 >= 0 and hist[last - (length - n) - 1] == hist[-length - 1]:
        length += 1
    nxt = [hist[i + n] for i in occ if i + n < len(hist)]
    agree = sum(t == cont[0] for t in nxt) / len(nxt) if nxt else 0.0
    return {
        "cont": cont,
        "match_len": min(length, 32) / 32,
        "in_prompt": 1.0 if last + n < n_prompt else 0.0,
        "agree": agree,
        "n_occ": len(occ) / 8,
        "recency": 1.0 / (1.0 + math.log1p(len(hist) - (last + n))),
    }


class State:
    """Per-request acceptance history, the part of the features the gate itself produces."""

    def __init__(self):
        self.ema, self.zero, self.last_m, self.run = 0.5, 0, 0, 0

    def vec(self, ev):
        return np.array([1.0, ev["match_len"], ev["in_prompt"], ev["agree"], ev["n_occ"], self.ema,
                         min(self.zero, 4) / 4, self.last_m / K, ev["recency"], min(self.run, 8) / 8])

    def record(self, offered, m):
        self.ema = 0.65 * self.ema + 0.35 * (m / max(1, offered))
        self.zero = self.zero + 1 if m == 0 else 0
        self.last_m = m
        self.run = self.run + 1 if m == offered else 0


class Shipped:
    """decideOnline without a drafter: draft while lookup rounds pay; probe while parked."""

    def __init__(self):
        self.mono_ema = self.ng_ema = self.mal = 0.0
        self.seen = False
        self.fallback, self.interval = 0, 8

    def decide(self, ev, st):
        pays = self.mono_ema <= 0 or self.ng_ema <= 0 or not self.seen or (1 + self.mal) * self.mono_ema >= self.ng_ema
        if pays:
            return K, False
        return (K, True) if self.fallback >= self.interval else (0, False)

    def record(self, k, m, wall, probe, emitted):
        if k == 0:
            self.mono_ema = wall if self.mono_ema <= 0 else 0.25 * wall + 0.75 * self.mono_ema
            self.fallback += 1
            return
        self.ng_ema = wall if self.ng_ema <= 0 else 0.25 * wall + 0.75 * self.ng_ema
        if probe and self.mono_ema > 0:
            self.interval = 8 if wall <= self.mono_ema * emitted else min(64, self.interval * 2)
        self.fallback = 0
        self.mal = m if not self.seen else 0.35 * m + 0.65 * self.mal
        self.seen = True


def depth_probs(w, x):
    """P(m >= j) for j = 1..K from one logit per depth."""
    q, p = [], 1.0
    for j in range(K):
        p *= 1 / (1 + math.exp(-float(w[j] @ x)))
        q.append(p)
    return q


def best_k(q, switch):
    """Depth with the most tokens per ms, 0 when a single-token step beats every depth."""
    best, rate = 0, 1 / MONO
    for k in range(1, K + 1):
        r = (1 + sum(q[:k])) / (VER[k + 1] + switch)
        if r > rate:
            best, rate = k, r
    return best


class Learned:
    """The shipped gate, with a learned veto: evidence scores each round's depth before it is paid for."""

    def __init__(self, w, margin=0.0, ship=True):
        self.w, self.margin = w, margin
        self.base = Shipped() if ship else None

    def decide(self, ev, st):
        q = depth_probs(self.w, st.vec(ev))
        k = best_k(q, SWITCH + self.margin)
        if k == 0:
            return 0, False
        if self.base:
            kb, probe = self.base.decide(ev, st)
            return (min(k, kb), probe) if kb else (0, False)
        return k, False

    def record(self, *a):
        if self.base:
            self.base.record(*a)


class Oracle:
    def __init__(self, stream_ref):
        self.ref = stream_ref

    def decide(self, ev, st):
        return ev["oracle_k"], False

    def record(self, *a):
        pass


def simulate(prompt, stream, policy, rows=None):
    hist = list(prompt) + [stream[0]]
    pos, t, last_shape = 1, MONO, 1
    st = State()
    rounds = acc = 0
    while pos < len(stream):
        ev = evidence(hist, len(prompt))
        k, probe = 0, False
        if ev:
            room = len(stream) - pos
            cont = ev["cont"][:min(K, room)]
            m_full = 0
            while m_full < len(cont) and cont[m_full] == stream[pos + m_full]:
                m_full += 1
            # oracle: the depth that maximises this round's own tokens/ms
            ev["oracle_k"] = max(range(0, len(cont) + 1), key=lambda kk: (
                (1 + min(m_full, kk)) / (VER[kk + 1] + (SWITCH if last_shape == 1 else 0)) if kk else 1 / MONO))
            if rows is not None and len(cont) == K:
                rows.append((st.vec(ev), m_full))
            k, probe = policy.decide(ev, st)
            k = min(k, len(cont))
        shape = 1 + k
        sw = SWITCH if (shape > 1) != (last_shape > 1) else 0.0
        if k:
            m = min(m_full, k)
            emitted = min(m + 1, len(stream) - pos)
            wall = VER[shape] + sw
            rounds += 1
            acc += m
            st.record(k, m)
        else:
            m, emitted, wall = 0, 1, MONO + sw
        policy.record(k, m, wall, probe, emitted)
        t += wall
        hist += stream[pos:pos + emitted]
        pos += emitted
        last_shape = shape
    return t * (RING_TAX if rounds or True else 1), rounds, acc


def score(streams, make):
    out, ta_all, tb_all = {}, 0.0, 0.0
    for name, (prompt, stream) in streams.items():
        tb, rounds, acc = simulate(prompt, stream, make(stream))
        ta = MONO * len(stream)
        out[name] = (ta / tb, rounds, acc)
        ta_all += ta
        tb_all += tb
    return ta_all / tb_all, out


def collect(streams):
    """Training rows under the always-draft policy: every candidate round, its evidence and outcome."""
    rows = []
    for prompt, stream in streams.values():
        simulate(prompt, stream, Always(), rows)
    X = np.array([r[0] for r in rows])
    m = np.array([r[1] for r in rows])
    return X, m


class Always:
    def decide(self, ev, st):
        return K, False

    def record(self, *a):
        pass


def fit(X, m, l2=1.0, steps=3000, lr=0.5):
    """One logistic per depth: P(m >= j | m >= j-1)."""
    w = np.zeros((K, X.shape[1]))
    for j in range(K):
        keep = m >= j
        Xj, yj = X[keep], (m[keep] >= j + 1).astype(float)
        if len(yj) < 8:
            continue
        wj = np.zeros(X.shape[1])
        for _ in range(steps):
            p = 1 / (1 + np.exp(-np.clip(Xj @ wj, -30, 30)))
            g = Xj.T @ (p - yj) / len(yj) + l2 * np.r_[0, wj[1:]] / len(yj)
            wj -= lr * g
        w[j] = wj
    return w


def show(title, streams, make):
    pooled, per = score(streams, make)
    worst = min(v[0] for v in per.values())
    print(f"  {title:28s} pooled {pooled:.3f} worst {worst:.3f} | " +
          " ".join(f"{n}:{v[0]:.3f}({v[1]}r,{v[2]}a)" for n, v in per.items()))
    return pooled, worst


if __name__ == "__main__":
    tr, dv, ho = train(), dev(), heldout()
    X, m = collect(tr)
    print(f"train rounds {len(m)}  m histogram {np.bincount(m, minlength=K + 1).tolist()}  mean m {m.mean():.2f}")
    Xd, md = collect(dv)
    print(f"dev   rounds {len(md)}  m histogram {np.bincount(md, minlength=K + 1).tolist()}  mean m {md.mean():.2f}")
    Xh, mh = collect(ho)
    print(f"held  rounds {len(mh)}  m histogram {np.bincount(mh, minlength=K + 1).tolist()}  mean m {mh.mean():.2f}")
    l2 = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    w = fit(X, m, l2=l2)
    np.set_printoptions(precision=2, suppress=True)
    print("weights per depth:", FEATS)
    print(w)
    for title, streams in (("TRAIN", tr), ("DEV (5060 Ti panel v3 streams)", dv), ("HELD-OUT (5060 Ti streams)", ho)):
        print(title)
        show("shipped (price gate)", streams, lambda s: Shipped())
        show("always K=3", streams, lambda s: Always())
        show("learned veto + shipped", streams, lambda s: Learned(w))
        show("learned veto alone", streams, lambda s: Learned(w, ship=False))
        show("oracle depth", streams, lambda s: Oracle(s))
