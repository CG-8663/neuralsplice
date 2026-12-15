#!/usr/bin/env python3
"""Replay the no-drafter lookup controller on exact greedy streams and model its wall time.

Inputs: panel reference (prompt ids) and full 128-token streams (all legs are identical).
The controller mirrors splice-core metacontroller.decideOnline (no drafter) and
driver.historyContinuation: a draft is the continuation after the last earlier occurrence of
the last `n` history tokens, at most K tokens; a round emits accepted + 1 tokens.
Cost model (RTX 5060 Ti microbench): one row MONO ms, W-row verify VER[W] ms, plus SWITCH ms each
time the batch shape changes between one row and several. Usage: gate_sim.py panel-reference.json panel-rows.json [switch_ms ...]
"""
import json
import sys

MONO = 9.2
VER = {2: 13.6, 3: 17.0, 4: 21.5}
K = 3


def continuation(hist, n):
    if len(hist) <= n:
        return []
    tail = hist[-8192:]
    pat = tail[-n:]
    for i in range(len(tail) - 1 - n, -1, -1):   # findLast over tail[0 .. len-1)
        if tail[i:i + n] == pat:
            return tail[i + n:]
    return []


def coherence_alert(out, clamp=True):
    """telemetry.updateCoherenceSignals over the last 64 emitted tokens; decideOnline parks on it."""
    if not clamp:
        return False
    ring = out[-64:]
    n = len(ring)
    if n < 4:
        return False
    rec = lambda i: ring[n - 1 - i]
    best = 0
    for p in range(1, min(8, n // 2) + 1):
        m = 0
        while m + p < n and rec(m) == rec(m + p):
            m += 1
        best = max(best, m // p)
    probe = min(16, n - 2)
    rep = 0
    for i in range(probe):
        a0, a1 = rec(i), rec(i + 1)
        if any(rec(j) == a0 and rec(j + 1) == a1 for j in range(i + 1, n - 1)):
            rep += 1
    return best >= 3 or rep / probe >= 0.80


class Gate:
    """Online no-drafter policy: draft on a match while lookup rounds pay; probe while parked."""

    def __init__(self, mode, n=3, min_cont=1, clamp=True):
        self.mode, self.n, self.min_cont, self.clamp = mode, n, min_cont, clamp
        self.mono_ema = self.ng_ema = 0.0
        self.mal = 0.0
        self.seen = False
        self.fallback = 0
        self.interval = 8

    def pays(self):
        if self.mode == "always":
            return True
        if self.mono_ema <= 0 or self.ng_ema <= 0 or not self.seen:
            return True
        return (1 + self.mal) * self.mono_ema >= self.ng_ema

    def decide(self, cont):
        found = len(cont) >= self.min_cont
        if not found:
            return 0, False
        if self.pays():
            return K, False
        if self.fallback >= self.interval:
            return K, True
        return 0, False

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


def simulate(prompt, stream, gate, switch, charge_switch=False):
    hist = list(prompt) + [stream[0]]   # the prefill emits the first token
    pos, t, rounds, acc, last_shape = 1, 0.0, 0, 0, 1
    t += MONO
    while pos < len(stream):
        cont = continuation(hist, gate.n)
        k, probe = gate.decide(cont)
        if coherence_alert(stream[:pos], gate.clamp):
            k, probe = 0, False
        draft = cont[:min(k, len(cont), len(stream) - pos)] if k else []
        shape = 1 + len(draft)
        sw = switch if (shape > 1) != (last_shape > 1) else 0.0
        if draft:
            m = 0
            while m < len(draft) and draft[m] == stream[pos + m]:
                m += 1
            emitted = min(m + 1, len(stream) - pos)
            wall = VER[shape] + sw
            rounds += 1
            acc += m
        else:
            m, emitted, wall = 0, 1, MONO + sw
        # charge_switch: the 4->1 switch after a round is billed to the round, not to single-token decode
        if charge_switch and not draft and last_shape > 1:
            gate.ng_ema += 0.25 * sw
            gate.record(0, 0, MONO, False, 1)
        else:
            gate.record(len(draft), m, wall, probe, emitted)
        t += wall
        hist += stream[pos:pos + emitted]
        pos += emitted
        last_shape = shape
    return t, rounds, acc


def main():
    ref = json.load(open(sys.argv[1]))
    rows = json.load(open(sys.argv[2]))
    streams = {r["prompt"]: r["ids"] for r in rows}
    measured = {"code-1": 3, "code-2": 5, "reason-1": 6, "reason-2": 9, "edit-1": 20, "edit-2": 30, "sum-1": 30, "sum-2": 1}
    switches = [float(x) for x in sys.argv[3:]] or [3.5]
    variants = [("v2 gate (as shipped)", dict(mode="price"), False),
                ("v2 gate + switch billed", dict(mode="price"), True),
                ("n=4", dict(mode="price", n=4), True),
                ("n=5", dict(mode="price", n=5), True),
                ("n=6", dict(mode="price", n=6), True),
                ("n=8", dict(mode="price", n=8), True),
                ("n=4 cont>=3", dict(mode="price", n=4, min_cont=3), True),
                ("noclamp n=3", dict(mode="price", clamp=False), True),
                ("noclamp n=4", dict(mode="price", n=4, clamp=False), True),
                ("noclamp n=5", dict(mode="price", n=5, clamp=False), True),
                ("noclamp n=6", dict(mode="price", n=6, clamp=False), True),
                ("noclamp n=8", dict(mode="price", n=8, clamp=False), True)]
    for sw in switches:
        print(f"== switch {sw} ms (ring tax 0.8% applied to the composite)")
        for name, kw, bill in variants:
            out, tot_a, tot_b = [], 0.0, 0.0
            for p, s in streams.items():
                s = s[:len(ref[p]["reference_ids"])] if ref[p]["reference_ids"][-1:] != s[len(ref[p]["reference_ids"]) - 1:len(ref[p]["reference_ids"])] else s
                if not s:
                    continue   # stock ended at once; with stop-on-eog nothing is decoded
                tb, rounds, acc = simulate(ref[p]["prompt_ids"], s, Gate(**kw), sw, bill)
                tb *= 1.008
                ta = MONO * len(s)
                tot_a += ta; tot_b += tb
                out.append(f"{p}:{ta / tb:.3f}({rounds}r{'/' + str(measured[p]) if name.startswith('v2 gate (') and p in measured else ''})")
            worst = min(float(x.split(':')[1][:5]) for x in out)
            print(f"  {name:24s} pooled {tot_a / tot_b:.3f} worst {worst:.3f} | " + " ".join(out))


if __name__ == "__main__":
    main()
