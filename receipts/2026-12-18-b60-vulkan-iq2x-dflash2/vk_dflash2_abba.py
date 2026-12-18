#!/usr/bin/env python3
"""Plain vs DFlash2 speculative decode, llama.cpp Vulkan, one Intel Arc Pro B60.

One llama-server process per arm, strict order (default plain,spec,spec,plain), the same
12 frozen prompts in the same order on every arm, greedy, `cache_prompt` off, one slot.
Per request it records the generated token ids (native /completion `return_tokens`), their
sha256, the server's own timings and the draft counters. Parity is judged on the full token
id list (an arm pair "matches" only if every id is equal).

Environment (all required unless defaulted):
  VK_SERVER   llama-server binary (Vulkan build), LD_LIBRARY_PATH is set to its directory
  VK_MODEL    target GGUF
  VK_DRAFT    DFlash2 drafter GGUF
  VK_PROMPTS  frozen prompt JSON ({"prompts": {name: question}})
  VK_OUT      output directory
  VK_ORDER    arm order, default plain,spec,spec,plain
  VK_NMAX     --spec-draft-n-max, default 4
  VK_MAXTOK   n_predict, default 96
  VK_CTX      context, default 4096
  VK_PORT     first port, default 18410
  VK_EXTRA    extra llama-server args for BOTH arms (shell-split)
"""
import hashlib
import json
import os
import shlex
import statistics
import subprocess as sp
import sys
import time
import urllib.request as u
from pathlib import Path

SRV = os.environ["VK_SERVER"]
MODEL = os.environ["VK_MODEL"]
DRAFT = os.environ["VK_DRAFT"]
OUT = Path(os.environ["VK_OUT"])
PROMPTS = json.loads(Path(os.environ["VK_PROMPTS"]).read_text())["prompts"]
ORDER = os.environ.get("VK_ORDER", "plain,spec,spec,plain").split(",")
N_MAX = os.environ.get("VK_NMAX", "4")
MAXTOK = int(os.environ.get("VK_MAXTOK", "96"))
CTX = os.environ.get("VK_CTX", "4096")
PORT = int(os.environ.get("VK_PORT", "18410"))
EXTRA = shlex.split(os.environ.get("VK_EXTRA", ""))
OUT.mkdir(parents=True, exist_ok=True)


def wrap(q):
    return ("<|im_start|>user\n" + q + " /no_think<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def call(url, data=None, timeout=900):
    req = (u.Request(url, json.dumps(data).encode(), {"Content-Type": "application/json"})
           if data is not None else u.Request(url))
    with u.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def boot(arm, port, leg):
    cmd = [SRV, "-m", MODEL, "-ngl", "999", "-fa", "on", "-c", CTX, "--parallel", "1",
           "--host", "127.0.0.1", "--port", str(port), *EXTRA]
    if arm == "spec":
        cmd += ["-md", DRAFT, "--spec-type", "draft-dflash2", "--spec-draft-n-max", N_MAX]
    log = open(OUT / f"server-leg{leg}-{arm}.log", "wb")
    env = os.environ | {"LD_LIBRARY_PATH": str(Path(SRV).parent)}
    p = sp.Popen(cmd, stdout=log, stderr=sp.STDOUT, env=env, start_new_session=True)
    deadline = time.monotonic() + 900
    while p.poll() is None and time.monotonic() < deadline:
        try:
            call(f"http://127.0.0.1:{port}/health", timeout=10)
            return p, log, cmd
        except OSError:
            time.sleep(1)
    p.kill()
    raise RuntimeError(f"{arm} failed to boot")


def run_leg(arm, port, leg):
    p, log, cmd = boot(arm, port, leg)
    rows = []
    try:
        base = f"http://127.0.0.1:{port}"
        # one untimed request so first-touch / pipeline creation is outside the rows
        call(base + "/completion", {"prompt": wrap("Say hello."), "n_predict": 8,
                                   "temperature": 0, "cache_prompt": False})
        for name, q in PROMPTS.items():
            t0 = time.monotonic()
            d = call(base + "/completion", {
                "prompt": wrap(q), "n_predict": MAXTOK, "temperature": 0,
                "cache_prompt": False, "return_tokens": True})
            wall = time.monotonic() - t0
            tm = d.get("timings", {})
            ids = d.get("tokens")
            rows.append(dict(
                leg=leg, arm=arm, name=name, wall=wall,
                tok_s=tm.get("predicted_per_second"), n=tm.get("predicted_n"),
                prompt_n=tm.get("prompt_n"), draft_n=tm.get("draft_n"),
                draft_acc=tm.get("draft_n_accepted"),
                ids=ids, ids_sha=hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16] if ids else None,
                text_sha=hashlib.sha256(d.get("content", "").encode()).hexdigest()[:16]))
            print(f"leg{leg} {arm} {name}: {tm.get('predicted_per_second', 0):.2f} tok/s "
                  f"n={tm.get('predicted_n')} acc {tm.get('draft_n_accepted')}/{tm.get('draft_n')}",
                  flush=True)
    finally:
        p.terminate()
        try:
            p.wait(30)
        except sp.TimeoutExpired:
            p.kill()
        log.close()
    (OUT / f"argv-leg{leg}-{arm}.txt").write_text(" ".join(shlex.quote(c) for c in cmd) + "\n")
    return rows


def main():
    rows = []
    for leg, arm in enumerate(ORDER, 1):
        rows += run_leg(arm, PORT + leg, leg)
    with (OUT / "rows.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for arm in ("plain", "spec"):
        xs = [r["tok_s"] for r in rows if r["arm"] == arm and r["tok_s"]]
        if xs:
            print(f"{arm}: median {statistics.median(xs):.2f} tok/s over {len(xs)} requests")
    ref = {}
    for r in rows:
        if r["arm"] == "plain" and r["ids"] is not None:
            ref.setdefault(r["name"], r["ids"])
    same = tot = 0
    for r in rows:
        if r["arm"] == "spec" and r["name"] in ref and r["ids"] is not None:
            tot += 1
            same += r["ids"] == ref[r["name"]]
    print(f"parity: {same}/{tot} spec requests token-identical to the first plain leg")


if __name__ == "__main__":
    sys.exit(main())
