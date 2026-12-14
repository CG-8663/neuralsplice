#!/usr/bin/env python3
"""Rung-2 validation: ls-worker-llamacpp on the FULL model (0:L) must produce
the same greedy tokens as llama.cpp itself on the same weights.

Creates LSP1 channels (fp32 hidden cap), spawns the C worker --first --last,
feeds token ids, consumes argmax, chains N decode steps. Prints the token
sequence so it can be eyeballed against `llama-cli --prompt ... --greedy`.
"""

import argparse
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
from layersplice import mailbox as mb  # noqa: E402


class Chan:
    def __init__(self, ep):
        self.ep = ep

    def produce(self, arr, end=False):
        arr = np.ascontiguousarray(arr)
        self.ep.send_frame(arr.tobytes(), tuple(arr.shape),
                           mb.FLAG_END_OF_SESSION if end else 0)

    def consume(self, timeout_s):
        buf, shape, flags, _end = self.ep.recv_frame(int(timeout_s * 1e9))
        return np.frombuffer(buf, dtype=np.uint32).reshape(shape), flags

ap = argparse.ArgumentParser()
ap.add_argument("--worker", required=True, help="ls-worker-llamacpp binary")
ap.add_argument("--model", required=True, help="GGUF path")
ap.add_argument("--tokens", required=True, help="space-separated token ids")
ap.add_argument("--layers", required=True, help="0:L")
ap.add_argument("--steps", type=int, default=8)
ap.add_argument("--n-embd", type=int, default=2560)
ap.add_argument("--n-ctx", type=int, default=8192)
ap.add_argument("--session", default="lscpp0")
args = ap.parse_args()

lo, hi = args.layers.split(":")
dir_ = mb.session_dir(args.session)
for name, shape, dt in [("w_in", (1, args.n_ctx), "u32"),
                        ("w_out", (1, args.n_ctx), "u32")]:
    try:
        os.unlink(mb.channel_path(args.session, name))
    except FileNotFoundError:
        pass
    mb.ChannelWriter.create(args.session, name, shape, dt).close()

in_ch = Chan(mb.ChannelWriter.attach(args.session, "w_in"))
out_ch = Chan(mb.ChannelReader.open(args.session, "w_out"))

ready = f"/tmp/ls-{args.session}.ready"
log = f"/tmp/ls-{args.session}.log"
env = dict(os.environ)
env["LS_ENGINE"] = "llamacpp"
proc = subprocess.Popen(
    [args.worker, "--model", args.model, "--layers", args.layers,
     "--first", "--last", "--session", args.session,
     "--chan-in", "w_in", "--chan-out", "w_out",
     "--ready-file", ready, "--n-ctx", str(args.n_ctx)],
    stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)

t0 = time.monotonic()
while not os.path.exists(ready):
    if time.monotonic() - t0 > 120 or proc.poll() is not None:
        print("worker died/never ready; log:", log); sys.exit(1)
    time.sleep(0.05)
print(f"worker ready in {time.monotonic()-t0:.1f}s", flush=True)

ids = [int(x) for x in args.tokens.split()]
seq = list(ids)
for step in range(args.steps):
    in_ch.produce(np.array([seq if step == 0 else [seq[-1]]], dtype=np.uint32))
    arr, flags = out_ch.consume(120.0)
    # last-stage output is u32 token bytes regardless of channel dtype
    tok = int(arr.reshape(-1).view(np.uint32)[0])
    seq.append(tok)
    print(f"step {step}: argmax={tok}", flush=True)
in_ch.produce(np.array([[0]], dtype=np.uint32), end=True)
proc.wait(timeout=30)
print("SEQ:", " ".join(map(str, seq)))
