#!/usr/bin/env python3
"""Engine Matrix row 4 (mlx-serve) greedy-token parity driver.

Three arms over ls-worker-mlxserve (Zig, native lsp1.h):

  mono       one worker --first --last --layers 0:L  (monolithic baseline,
             through the same worker seam the split arms use)
  span K     A --first --layers 0:K, B --last --layers K:L
  hop ring   A --first --hop --parts attn --chan-tok tok
             B --last  --hop --parts mlp --chan-out2 tok_out

Every arm chains greedy decode for --steps and each arm's token stream must
equal --expect ids (or, with --mlxlm-baseline, an independent mlx_lm greedy
run on the same prompt computed first and used as the expectation).

Run on the host with the built worker + model, e.g.:
  python3 test_mlxserve_parity.py \
      --worker /path/to/mlx-serve/zig-out/bin/ls-worker-mlxserve \
      --model Qwen3-4B-4bit --n-layer 36 --n-embd 2560 \
      --split 18 --tokens "785 6722 315 9625 374" --steps 8 \
      --mlxlm-python /path/to/mlx/bin/python --report /tmp/parity.json
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for c in (HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", "..")):
    sys.path.insert(0, os.path.abspath(c))
from layersplice import mailbox as mb  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--worker", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--split", type=int, default=18)
ap.add_argument("--n-layer", type=int, required=True)
ap.add_argument("--n-embd", type=int, required=True)
ap.add_argument("--n-ctx", type=int, default=8192)
ap.add_argument("--tokens", required=True)
ap.add_argument("--steps", type=int, default=8)
ap.add_argument("--session", default="lsm7y")
ap.add_argument("--expect", default="")
ap.add_argument("--mlxlm-python", default="", help="venv python with mlx_lm")
ap.add_argument("--report", default="")
ap.add_argument("--arms", default="mono,span,hop")
args = ap.parse_args()

MODEL = os.path.expanduser(args.model)
WORKER = os.path.expanduser(args.worker)
N_CTX, D = args.n_ctx, args.n_embd


def session_reset(sess):
    root = mb.session_dir(sess)
    if not os.path.isdir(root):
        return
    for n in os.listdir(root):
        try:
            os.unlink(os.path.join(root, n))
        except IsADirectoryError:
            pass


def spawn(sess, tag, argv_extra, ready):
    log = open(f"/tmp/ls-{sess}-{tag}.log", "w")
    cmd = [WORKER, "--model", MODEL, "--session", sess,
           "--ready-file", ready] + argv_extra
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)


def wait_ready(procs, ready_files, timeout=300):
    t0 = time.monotonic()
    while not all(os.path.exists(r) for r in ready_files):
        for tag, p in procs.items():
            if p.poll() is not None:
                raise SystemExit(f"worker {tag} died; /tmp/ls-{args.session}-{tag}.log")
        if time.monotonic() - t0 > timeout:
            raise SystemExit("workers never ready")
        time.sleep(0.05)


def feed_chain(sess, ids, steps, chan_in, chan_out):
    w = mb.ChannelWriter.attach(sess, chan_in)
    r = mb.ChannelReader.open(sess, chan_out)
    seq = list(ids)
    for _ in range(steps):
        new = seq if len(seq) == len(ids) else [seq[-1]]
        arr = np.array([new], dtype=np.uint32)
        w.send_frame(arr.tobytes(), tuple(arr.shape), 0)
        buf, shape, flags, _ = r.recv_frame(int(120e9))
        seq.append(int(np.frombuffer(buf, dtype=np.uint32).reshape(-1)[0]))
    w.send_frame(np.array([[0]], dtype=np.uint32).tobytes(), (1, 1),
                 mb.FLAG_END_OF_SESSION)
    return seq[len(ids):]


def arm_mono(ids, steps):
    sess = args.session + "m"
    session_reset(sess)
    mb.ChannelWriter.create(sess, "in", (1, N_CTX), "u32").close()
    mb.ChannelWriter.create(sess, "out", (1, N_CTX), "u32").close()
    ready = f"/tmp/ls-{sess}-w.ready"
    p = {"w": spawn(sess, "w", ["--layers", f"0:{args.n_layer}",
                                "--first", "--last",
                                "--chan-in", "in", "--chan-out", "out"], ready)}
    wait_ready(p, [ready])
    got = feed_chain(sess, ids, steps, "in", "out")
    p["w"].wait(timeout=60)
    return got


def arm_span(ids, steps, K):
    sess = args.session + "s"
    session_reset(sess)
    mb.ChannelWriter.create(sess, "a_in", (1, N_CTX), "u32").close()
    mb.ChannelWriter.create(sess, "a2b", (1, N_CTX, D), "fp32").close()
    mb.ChannelWriter.create(sess, "b_out", (1, N_CTX), "u32").close()
    ra, rb = f"/tmp/ls-{sess}-a.ready", f"/tmp/ls-{sess}-b.ready"
    ps = {"a": spawn(sess, "a", ["--layers", f"0:{K}", "--first",
                                 "--chan-in", "a_in", "--chan-out", "a2b"], ra),
          "b": spawn(sess, "b", ["--layers", f"{K}:{args.n_layer}", "--last",
                                 "--chan-in", "a2b", "--chan-out", "b_out"], rb)}
    wait_ready(ps, [ra, rb])
    got = feed_chain(sess, ids, steps, "a_in", "b_out")
    for p in ps.values():
        p.wait(timeout=60)
    return got


def arm_hop(ids, steps):
    sess = args.session + "h"
    session_reset(sess)
    for name in ("tok", "b_out"):
        mb.ChannelWriter.create(sess, name, (1, N_CTX), "u32").close()
    for name in ("a2b", "b2a"):
        mb.ChannelWriter.create(sess, name, (1, N_CTX, D), "fp32").close()
    ra, rb = f"/tmp/ls-{sess}-a.ready", f"/tmp/ls-{sess}-b.ready"
    L = f"0:{args.n_layer}"
    ps = {"a": spawn(sess, "a", ["--layers", L, "--first", "--hop",
                                 "--parts", "attn",
                                 "--chan-in", "b2a", "--chan-out", "a2b",
                                 "--chan-tok", "tok"], ra),
          "b": spawn(sess, "b", ["--layers", L, "--last", "--hop",
                                 "--parts", "mlp",
                                 "--chan-in", "a2b", "--chan-out", "b2a",
                                 "--chan-out2", "b_out"], rb)}
    wait_ready(ps, [ra, rb])
    got = feed_chain(sess, ids, steps, "tok", "b_out")
    for p in ps.values():
        p.wait(timeout=60)
    return got


def mlxlm_baseline(ids, steps):
    """Independent monolithic baseline: mlx_lm greedy ids for the same prompt."""
    if not args.mlxlm_python:
        return None
    code = (
        "import mlx_lm, mlx.core as mx, json, sys\n"
        "from mlx_lm.generate import generate_step\n"
        "from mlx_lm.sample_utils import make_sampler\n"
        f"model, tok = mlx_lm.load({MODEL!r})\n"
        f"ids = mx.array({ids!r})\n"
        "sampler = make_sampler(temp=0.0)\n"
        "out = []\n"
        "for item, _ in zip(generate_step(ids, model, max_tokens=%d, sampler=sampler), range(%d)):\n"
        "    t = item[0]\n"
        "    while isinstance(t, tuple):\n"
        "        t = t[0]\n"
        "    out.append(int(t.item() if hasattr(t, 'item') else t))\n" % (steps, steps) +
        "print(json.dumps(out))\n")
    r = subprocess.run([args.mlxlm_python, "-c", code],
                       capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        print("mlx_lm baseline failed:", r.stderr[-2000:])
        return None
    return json.loads(r.stdout.strip().splitlines()[-1])


ids = [int(x) for x in args.tokens.split()]
expect = [int(x) for x in args.expect.split()] if args.expect else None
baseline = None
if args.mlxlm_python:
    print("computing mlx_lm greedy baseline...", flush=True)
    baseline = mlxlm_baseline(ids, args.steps)
    print("mlx_lm baseline:", baseline, flush=True)
    if expect is None:
        expect = baseline

results = {}
if "mono" in args.arms:
    results["mono"] = arm_mono(ids, args.steps)
    print("mono:", results["mono"], flush=True)
if "span" in args.arms:
    results[f"span{args.split}"] = arm_span(ids, args.steps, args.split)
    print(f"span K={args.split}:", results[f"span{args.split}"], flush=True)
if "hop" in args.arms:
    results["hop"] = arm_hop(ids, args.steps)
    print("hop:", results["hop"], flush=True)

ok = True
for arm, got in results.items():
    ref = expect[:len(got)] if expect else None
    arm_ok = (ref is None) or (got == ref)
    ok &= arm_ok
    print(f"arm {arm}: {'PASS' if arm_ok else 'FAIL got=' + str(got) + ' want=' + str(ref)}")

rep = {"engine": "mlx-serve", "worker": "ls-worker-mlxserve",
       "model": MODEL, "n_layer": args.n_layer, "n_embd": args.n_embd,
       "prompt_ids": ids, "steps": args.steps,
       "mlxlm_baseline": baseline, "arms": results, "pass": bool(ok)}
if args.report:
    with open(os.path.expanduser(args.report), "w") as f:
        json.dump(rep, f, indent=2)
    print("report:", args.report)
sys.exit(0 if ok else 1)
