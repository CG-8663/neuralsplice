#!/usr/bin/env python3
"""Rung-3 validation: two LSP1 workers split one model at layer K.

Stage A (--first): tokens -> layers [0,K) -> hidden [1,S,D] fp32
Stage B (--last):  hidden -> layers [K,L) -> argmax u32

Workers can be different binaries (--worker-a/--worker-b), letting mlx and
llama.cpp split a forward pass over the post-residual fp32 stream.
Compares greedy tokens against a reference seq (--expect 't0 t1 ...').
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
ap.add_argument("--worker-a", required=True)
ap.add_argument("--worker-b", required=True)
ap.add_argument("--model-a", required=True)
ap.add_argument("--model-b", required=True)
ap.add_argument("--split", type=int, required=True, help="layer boundary K")
ap.add_argument("--n-layer", type=int, default=36)
ap.add_argument("--tokens", required=True)
ap.add_argument("--steps", type=int, default=8)
ap.add_argument("--n-embd", type=int, default=2560)
ap.add_argument("--native", default="",
                help="GGUF shard for ls-worker-strata (--native)")
ap.add_argument("--ple-gguf", default="",
                help="PLE n-gram table for ls-worker-strata (--ple-gguf)")
ap.add_argument("--n-ctx", type=int, default=8192)
ap.add_argument("--session", default="lssplit0")
ap.add_argument("--expect", default="")
ap.add_argument("--ngl-a", type=int, default=-1)
ap.add_argument("--ngl-b", type=int, default=-1)
ap.add_argument("--threads-a", type=int, default=0)
ap.add_argument("--threads-b", type=int, default=0)
ap.add_argument("--parts-a", default="all", choices=["all", "attn", "mlp", "norm", "shared_expert", "routed_experts"])
ap.add_argument("--parts-b", default="all", choices=["all", "attn", "mlp", "norm", "shared_expert", "routed_experts"])
ap.add_argument("--component", action="store_true",
                help="per-layer ping-pong: A=attn hops, B=mlp hops, same range")
args = ap.parse_args()

mb.session_dir(args.session)
chans = [("a_in", (1, args.n_ctx), "u32"),
         ("a2b", (1, args.n_ctx, args.n_embd), "fp32"),
         ("b_out", (1, args.n_ctx), "u32")]
if args.component:
    chans += [("tok", (1, args.n_ctx), "u32"),
              ("b2a", (1, args.n_ctx, args.n_embd), "fp32")]
for name, shape, dt in chans:
    try:
        os.unlink(mb.channel_path(args.session, name))
    except FileNotFoundError:
        pass
    mb.ChannelWriter.create(args.session, name, shape, dt).close()

ready_a = f"/tmp/ls-{args.session}a.ready"
ready_b = f"/tmp/ls-{args.session}b.ready"


def spawn(worker, model, layers, chan_in, chan_out, ready, first, last, tag,
          ngl, parts="all", threads=0, extra=None):
    env = dict(os.environ)
    env["LS_ENGINE"] = tag
    log = open(f"/tmp/ls-{args.session}-{tag}.log", "w")
    cmd = [worker, "--model", model, "--layers", layers,
           "--session", args.session, "--chan-in", chan_in,
           "--chan-out", chan_out, "--ready-file", ready]
    if first:
        cmd.append("--first")
    if last:
        cmd.append("--last")
    if worker.endswith("ls-worker-llamacpp"):
        cmd += ["--n-ctx", str(args.n_ctx), "--parts", parts]
        if ngl >= 0:
            cmd += ["--n-gpu-layers", str(ngl)]
        if threads > 0:
            cmd += ["--threads", str(threads)]
    elif worker.endswith("ls-worker-strata"):
        if args.native:
            cmd += ["--native", args.native]
        if args.ple_gguf:
            cmd += ["--ple-gguf", args.ple_gguf]
        if args.n_ctx:
            cmd += ["--n-ctx", str(args.n_ctx)]
        if threads > 0:
            cmd += ["--threads", str(threads)]
    elif parts != "all":
        cmd += ["--parts", parts]
    if extra:
        cmd += extra
    return subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)


if args.component:
    # ring: driver->tok->A(attn_i)->a2b->B(mlp_i)->b2a->A; argmax->b_out
    la = lb = f"0:{args.n_layer}"
    pa = spawn(args.worker_a, args.model_a, la, "b2a", "a2b",
               ready_a, True, False, "a", args.ngl_a, args.parts_a,
               args.threads_a,
               extra=["--hop", "--chan-tok", "tok"])
    pb = spawn(args.worker_b, args.model_b, lb, "a2b", "b2a",
               ready_b, False, True, "b", args.ngl_b, args.parts_b,
               args.threads_b,
               extra=["--hop", "--chan-out2", "b_out"])
elif args.parts_a != "all" or args.parts_b != "all":
    la = lb = f"0:{args.n_layer}"
    pa = spawn(args.worker_a, args.model_a, la, "a_in", "a2b",
               ready_a, True, False, "a", args.ngl_a, args.parts_a,
               args.threads_a)
    pb = spawn(args.worker_b, args.model_b, lb, "a2b",
               "b_out", ready_b, False, True, "b", args.ngl_b, args.parts_b,
               args.threads_b)
else:
    la, lb = f"0:{args.split}", f"{args.split}:{args.n_layer}"
    pa = spawn(args.worker_a, args.model_a, la, "a_in", "a2b",
               ready_a, True, False, "a", args.ngl_a, args.parts_a,
               args.threads_a)
    pb = spawn(args.worker_b, args.model_b, lb, "a2b",
               "b_out", ready_b, False, True, "b", args.ngl_b, args.parts_b,
               args.threads_b)

t0 = time.monotonic()
while not (os.path.exists(ready_a) and os.path.exists(ready_b)):
    if time.monotonic() - t0 > 180 or pa.poll() is not None or pb.poll() is not None:
        print("worker died; see /tmp/ls-%s-{a,b}.log" % args.session)
        sys.exit(1)
    time.sleep(0.05)
print(f"workers ready in {time.monotonic()-t0:.1f}s", flush=True)

a_in = Chan(mb.ChannelWriter.attach(args.session,
                                    "tok" if args.component else "a_in"))
b_out = Chan(mb.ChannelReader.open(args.session, "b_out"))

ids = [int(x) for x in args.tokens.split()]
expect = [int(x) for x in args.expect.split()] if args.expect else []
seq = list(ids)
t_start = time.perf_counter()
for step in range(args.steps):
    new = seq if step == 0 else [seq[-1]]
    a_in.produce(np.array([new], dtype=np.uint32))
    arr, flags = b_out.consume(120.0)
    tok = int(arr.reshape(-1)[0])
    seq.append(tok)
    status = ""
    if expect:
        status = "OK" if tok == expect[step] else f"MISMATCH want={expect[step]}"
    print(f"step {step}: argmax={tok} {status}", flush=True)
wall = time.perf_counter() - t_start
a_in.produce(np.array([[0]], dtype=np.uint32), end=True)
pa.wait(timeout=60); pb.wait(timeout=60)
print("SEQ:", " ".join(map(str, seq)))
print(f"wall: {wall:.2f}s for {args.steps} steps")
if expect:
    got = seq[len(ids):]
    print("PARITY:", "PASS" if got == expect[:len(got)] else "FAIL")
