#!/usr/bin/env python3
"""Replay a K policy over a survey.py map, without the card: how the door's rule was chosen.

    replay.py SURVEY.json ROUNDS.json     per prompt and pooled: plain, fixed K = 1, 2, 3, the door's rule, an oracle

SURVEY.json gives the drafter's accept length at every position of each reference. ROUNDS.json is a rounds.py
trace of the same set; it gives the median VERIFY cost per row count and the draft cost. A replayed round at
position t asks for K, lands min(K, survey[t]) and moves on by that plus one. Reflex mirrors ManagedReflex in
layer-splice/native/splice-core/src/driver.zig; the self-check below is the sequence driver.zig's own test pins.
"""
import json
from pathlib import Path
import random
import statistics
import sys


class Reflex:
    DEBT_LIMIT, COOL_FIRST, COOL_CAP, KEEP, NEWEST, MAX_K = 3.0, 4, 32, 31 / 32, 0.25, 16

    def __init__(self):
        self.plain = self.draft = self.row = self.debt = 0.0
        self.hits, self.trials = 1.0, 2.0
        self.seen = self.priced = self.cool = 0
        self.cool_len = self.COOL_FIRST

    def pick(self, ceiling):
        top = min(ceiling, self.MAX_K)
        if top == 0:
            return 0
        if self.seen == 0:
            return top
        if self.plain == 0:
            return 0
        if self.cool > 0:
            self.cool -= 1
            return 0
        if self.priced == 0:
            return top
        p, best, best_rate, tokens, run = self.hits / self.trials, 1, 0.0, 1.0, 1.0
        for k in range(1, top + 1):
            run *= p
            tokens += run
            rate = tokens / (self.plain + self.draft + self.row * k)
            if rate > best_rate:
                best, best_rate = k, rate
        return best

    def observe(self, offered, accepted, draft_us, verify_us):
        self.seen += 1
        if offered:
            self.hits = self.KEEP * self.hits + accepted
            self.trials = self.KEEP * self.trials + min(accepted + 1, offered)
        if self.seen == 1:
            return
        if not offered:
            self.plain = verify_us if self.plain == 0 else self.plain + self.NEWEST * (verify_us - self.plain)
            return
        row = max(0.0, verify_us - self.plain) / offered
        self.draft = draft_us if self.priced == 0 else self.draft + self.NEWEST * (draft_us - self.draft)
        self.row = row if self.priced == 0 else self.row + self.NEWEST * (row - self.row)
        self.priced += 1
        loss = (draft_us + verify_us) / self.plain - (accepted + 1)
        if loss < 0:
            self.cool_len = self.COOL_FIRST
        self.debt = max(0.0, self.debt + loss)
        if self.debt > self.DEBT_LIMIT:
            self.cool, self.cool_len, self.debt = self.cool_len, min(self.cool_len * 2, self.COOL_CAP), self.DEBT_LIMIT


def _never_lands():
    r, drafted = Reflex(), []
    for i in range(400):
        k = r.pick(3)
        r.observe(k, 0, 4200 if k else 0, 18300 + 3200 * k)
        if k:
            drafted.append(i)
    return drafted


assert _never_lands() == [0, 2, 3, 4, 5, 6, 7, 8, 13, 22, 39, 72, 105, 138, 171, 204, 237, 270, 303, 336, 369]


def replay(rows, choose, verify_ms, draft_ms, observe=None, k_max=3):
    """Milliseconds to emit the reference behind `rows`. choose(t, ceiling) -> K."""
    t = ms = drafted = rounds = 0
    while t < len(rows):
        k = choose(t, min(k_max, len(rows) - 1 - t))
        offered = min(k, rows[t][0])
        accepted = min(rows[t][1], offered)
        draft, verify = (draft_ms if k else 0.0), verify_ms[offered + 1]
        if observe:
            observe(offered, accepted, draft * 1e3, verify * 1e3)
        ms += draft + verify
        rounds += 1
        drafted += offered > 0
        t += accepted + 1
    return ms, rounds, drafted


def arms(rows, verify_ms, draft_ms):
    """ms per arm for one reference: plain, fixed K, the rule, and an oracle that asks for exactly what lands."""
    out = {f"K={k}": replay(rows, lambda t, c, k=k: min(k, c), verify_ms, draft_ms) for k in (0, 1, 2, 3)}
    reflex = Reflex()
    out["reflex"] = replay(rows, lambda t, c: reflex.pick(c), verify_ms, draft_ms, reflex.observe)
    out["oracle"] = replay(rows, lambda t, c: min(rows[t][1], c), verify_ms, draft_ms)
    return out


def synthetic(p, n, seed):
    """A stream whose proposals each land with probability p, as survey rows."""
    rnd, rows = random.Random(seed), []
    for _ in range(n):
        a = 0
        while a < 3 and rnd.random() < p:
            a += 1
        rows.append([3, a, 4, 0, 0, 0])
    return rows


def main():
    survey = json.loads(Path(sys.argv[1]).read_text())
    trace = json.loads(Path(sys.argv[2]).read_text())
    by_rows, drafts = {}, []
    for key, rounds in trace.items():
        if int(key.split("/")[0]) > 3:
            continue  # one VERIFY block only: a chained round is not a row price
        for r in rounds:
            by_rows.setdefault(r[2], []).append(r[4] / 1e3)
            if r[0]:
                drafts.append(r[3] / 1e3)
    verify_ms = {rows: statistics.median(v) for rows, v in by_rows.items()}
    draft_ms = statistics.median(drafts)
    print(f"VERIFY ms by rows {({k: round(v, 2) for k, v in sorted(verify_ms.items())})}, draft ms {draft_ms:.2f}")
    names = ["K=1", "K=2", "K=3", "reflex", "oracle"]
    print("| Set | " + " | ".join(names) + " | reflex rounds drafted |\n|---|" + "---:|" * (len(names) + 1))
    total = {}
    for prompt, rows in survey.items():
        got = arms(rows, verify_ms, draft_ms)
        for name, v in got.items():
            total[name] = total.get(name, 0.0) + v[0]
        print(f"| {prompt} | " + " | ".join(f"{got['K=0'][0] / got[n][0]:.3f}" for n in names)
              + f" | {got['reflex'][2]}/{got['reflex'][1]} |")
    print("| **pooled** | " + " | ".join(f"**{total['K=0'] / total[n]:.3f}**" for n in names) + " | |")
    for p in (0.0, 0.2, 0.35, 0.45, 0.55, 0.7, 0.85):
        total = {}
        for seed in range(40):
            for name, v in arms(synthetic(p, 191, seed), verify_ms, draft_ms).items():
                total[name] = total.get(name, 0.0) + v[0]
        print(f"| synthetic, each proposal lands with p = {p} | "
              + " | ".join(f"{total['K=0'] / total[n]:.3f}" for n in names) + " | |")


if __name__ == "__main__":
    main()
