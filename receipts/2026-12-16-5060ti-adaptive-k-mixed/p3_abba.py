#!/usr/bin/env python3
"""Mixed-regime ABBA: plain vs static K=3 vs Neural Reflex policies, one splice-core door per leg.

Every leg is a fresh `splice-core serve` (target + draft workers on one GPU). Each prompt is one
greedy /v1/completions call with prompt_token_ids; the rate is emitted tokens over HTTP wall
time, prefill included. Every leg's IDs are compared with the plain leg's IDs for the same prompt.
Learned-policy arms keep their --mc-state file across legs, as a long-running door would.
"""
import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

VOCAB = 151936


def http(url, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_ready(url, proc, deadline_s=300):
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        if proc.poll() is not None:
            raise RuntimeError(f"{url}: process exited {proc.returncode}")
        try:
            http(url, timeout=5)
            return
        except (OSError, ValueError):
            time.sleep(1)
    raise RuntimeError(f"{url}: not ready after {deadline_s}s")


def door_cmd(a, arm, session, port, state, trace=None):
    tgt = (f"{a.worker} --model {a.target} --first --last --session {session} --layers 0:{a.target_layers} "
           f"--n-gpu-layers 99 --n-ctx {a.n_ctx} --chan-in drv2a --chan-out b2drv")
    drf = (f"{a.worker} --model {a.draft} --first --last --session {session} --layers 0:{a.draft_layers} "
           f"--n-gpu-layers 99 --n-ctx {a.n_ctx} --chan-in d2w --chan-out w2d")
    chans = f"drv2a:u32:1x512;b2drv:fp32:1x{VOCAB}"
    arm, _, alt = arm.partition("#")  # "adaptive#old": the same arm on the --alt-core build
    cmd = [a.alt_core if alt else a.splice_core, "serve", "--session", session, "--in", "drv2a", "--out", "b2drv",
           "--listen", f"127.0.0.1:{port}", "--tokenize-url", f"{a.tok}/tokenize",
           "--detokenize-url", f"{a.tok}/detokenize", "--n-ctx", str(a.n_ctx), "--timeout", "300"]
    if arm == "plain":
        cmd += ["--chans", chans, "--spec-k", "0", "--metacontroller", "off", "--spawn", tgt]
        return cmd
    chans += ";d2w:u32:1x512;w2d:u32:1x512"
    cmd += ["--chans", chans, "--drafter", "d2w:w2d", "--draft-op", "--shared-gpu"]
    policy, _, depth = arm.partition(":")  # "adaptive:serve" = splice serve's defaults (K=4, no cap)
    if policy.startswith("k") and policy[1:].isdigit():
        cmd += ["--spec-k", policy[1:], "--metacontroller", "off"]
    else:
        cmd += ["--metacontroller", policy] + (["--spec-k", "4"] if depth == "serve" else
                                              ["--spec-k", "3", "--meta-max-k", "3"])
        if policy in ("online", "adaptive"):
            cmd += ["--mc-state", str(state)]
        if trace:  # diagnostic only: a trace adds a parity probe to every round
            cmd += ["--meta-trace", str(trace)]
    return cmd + ["--spawn", tgt, "--spawn", drf]


def run_leg(a, arm, prompts, out, leg, port):
    session = f"p3_{arm}_{leg}_{os.getpid()}"
    state = Path(a.state_dir) / f"{arm}.json"
    cmd = door_cmd(a, arm, session, port, state, a.trace and out / f"leg{leg:02d}-{arm}.trace.jsonl")
    with open(out / f"leg{leg:02d}-{arm}.log", "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        rows, stats = drive(proc, a, arm, prompts, leg, port)
    return rows, stats, cmd


def drive(proc, a, arm, prompts, leg, port):
    rows = []
    try:
        wait_ready(f"http://127.0.0.1:{port}/health", proc)
        http(f"http://127.0.0.1:{port}/v1/completions",
             {"prompt_token_ids": prompts[0]["ids"][:16], "max_tokens": 8, "temperature": 0})
        for p in prompts:
            t0 = time.perf_counter()
            r = http(f"http://127.0.0.1:{port}/v1/completions",
                     {"prompt_token_ids": p["ids"], "max_tokens": a.max_tokens, "temperature": 0})
            wall = time.perf_counter() - t0
            ids = r["choices"][0]["token_ids"]
            rows.append({"leg": leg, "arm": arm, "prompt": p["name"], "cls": p["cls"], "wall_s": wall,
                         "n": len(ids), "ids": ids,
                         "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()})
        stats = http(f"http://127.0.0.1:{port}/v1/splice/stats")
    finally:
        os.killpg(proc.pid, signal.SIGTERM)  # the door checkpoints learned state on TERM
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    return rows, stats


def summarize(rows, ref):
    arms = {}
    for r in rows:
        want = ref[r["prompt"]]
        r["exact"] = r["ids"] == want
        s = arms.setdefault(r["arm"], {"tok": 0, "wall": 0.0, "exact": 0, "calls": 0, "cls": {}, "prompt": {}})
        s["tok"] += r["n"]
        s["wall"] += r["wall_s"]
        s["exact"] += r["exact"]
        s["calls"] += 1
        for key, name in (("cls", r["cls"]), ("prompt", r["prompt"])):
            c = s[key].setdefault(name, [0, 0.0])
            c[0] += r["n"]
            c[1] += r["wall_s"]
    out = {}
    for arm, s in arms.items():
        out[arm] = {"tok_s": round(s["tok"] / s["wall"], 3), "tokens": s["tok"], "wall_s": round(s["wall"], 3),
                    "exact_calls": f"{s['exact']}/{s['calls']}",
                    "cls_tok_s": {k: round(v[0] / v[1], 3) for k, v in s["cls"].items()},
                    "prompt_tok_s": {k: round(v[0] / v[1], 3) for k, v in s["prompt"].items()}}
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("splice-core", "worker", "target", "draft", "tok", "panel", "out", "state-dir"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--target-layers", type=int, default=36)
    ap.add_argument("--draft-layers", type=int, default=28)
    ap.add_argument("--n-ctx", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=192)
    ap.add_argument("--arms", default="plain,k3,on,online,adaptive")
    ap.add_argument("--reps", type=int, default=2, help="ABBA blocks: forward then reverse arm order")
    ap.add_argument("--port", type=int, default=18192)
    ap.add_argument("--trace", action="store_true", help="diagnostic per-round controller trace (not for timing)")
    ap.add_argument("--alt-core", default="", help="splice-core build for arms named ARM#tag")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Path(a.state_dir).mkdir(parents=True, exist_ok=True)
    panel = json.loads(Path(a.panel).read_text())
    prompts = []
    for p in panel["prompts"]:
        ids = http(f"{a.tok}/tokenize", {"content": p["text"], "add_special": False})["tokens"]
        prompts.append({**p, "ids": ids})
    arms = a.arms.split(",")
    order = []
    for _ in range(a.reps):
        order += arms + arms[::-1]
    rows, stats, cmds = [], {}, {}
    for leg, arm in enumerate(order):
        rws, st, cmd = run_leg(a, arm, prompts, out, leg, a.port)
        rows += rws
        stats[f"{leg:02d}-{arm}"] = st
        cmds[arm] = cmd
        print(f"leg {leg:02d} {arm:9s} {sum(r['n'] for r in rws) / sum(r['wall_s'] for r in rws):8.2f} tok/s",
              flush=True)
    ref_arm = "plain" if "plain" in arms else arms[0]  # plain greedy decode is the reference when it ran
    ref = {r["prompt"]: r["ids"] for r in rows if r["arm"] == ref_arm and r["leg"] == order.index(ref_arm)}
    summary = summarize(rows, ref)
    (out / "rows.json").write_text(json.dumps(rows))
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    (out / "summary.json").write_text(json.dumps({"order": order, "reference_arm": ref_arm, "commands": cmds,
                                                  "arms": summary,
                                                  "prompt_ids": {p["name"]: p["ids"] for p in prompts}}, indent=1))
    for arm, s in summary.items():
        print(f"{arm:9s} {s['tok_s']:8.2f} tok/s exact {s['exact_calls']} {s['cls_tok_s']}")
    return 0 if all(r["exact"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
