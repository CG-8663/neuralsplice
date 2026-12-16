#!/usr/bin/env python3
"""CPU replay on the host: the real draft worker, a recorded target, plain steps between rounds.

The target replays a committed greedy stream (harness.py), so tokens are exact by construction; what changes with
the code under test is how many proposals the drafter gets right after plain steps.
    R=<run dir> PYTHONPATH=<layer-splice> sync_replay.py ev-code    (prompt ids from $R/out32, tokens from #100)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness  # noqa: E402

R = os.environ["R"]
HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(R, "ns/layer-splice/native/ls-worker-llamacpp")
D = os.path.join(os.environ["HOME"], "models/gguf/split-harness/Qwen3-1.7B-Q4_K_M.gguf")
name = sys.argv[1]
prompt = json.load(open(f"{R}/out32/ids-{name}.json"))
run = json.load(open(f"{HERE}/../2026-12-16-gb10-margin-veto/out32/abba-a/{name}-rep0/g13c.json"))
tokens = run["arms"]["g13c"]["tokens"]
gaps = [10.0] * len(tokens)    # wide margins: the near-tie guard stays out of the comparison


class Every:
    """Veto on a fixed pattern: S speculates, M takes a plain step."""

    def __init__(self, pattern):
        self.pattern, self.i = pattern, 0

    def decide(self, _feats):
        self.i += 1
        return self.pattern[(self.i - 1) % len(self.pattern)] == "M"


for label, kw in [("static", {}), ("probe8", {"probe_every": 8}), ("SM", {"veto": Every("SM")})]:
    _toks, _p, _d, _g, spec = harness.run(W, D, 28, prompt, tokens, gaps, **kw)
    print(label, json.dumps(spec), "accept=%.3f" % (spec["accepted"] / max(1, spec["offered"])), flush=True)
