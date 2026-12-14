"""CPU parity from native/: python3 test_spec_parity_live.py TARGET.gguf DRAFT.gguf URL

Run llama-server -m TARGET.gguf -ngl 0 -t 4 -tb 4 -c 512 -np 1 at URL.
Fixture: Qwen2.5-1.5B-Instruct Q4_K_M + Qwen3-0.6B Q8_0, llama.cpp 87fc32a.
Append --cuda for Qwen3-4B-Instruct-2507 Q4_K_M + Qwen3-0.6B Q4_0
with a matching -ngl 99 -c 2048 native server on the RTX 5060 Ti.
"""
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layersplice import mailbox

PROMPT = ("Explain the difference between a mutex and a semaphore to a junior developer, "
          "with a short real-world analogy and a two-sentence code-level example.")


CUDA_PROMPT = ("<|im_start|>user\nExplain how a cold front causes thunderstorms. Walk through "
               "the physics step by step with an example from the Great Plains. Use plain English "
               "and write at least three paragraphs. /no_think<|im_end|>\n"
               "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def drive(target, draft, ids, mode, n, cuda):
    session = f"parity-{os.getpid()}-{mode}"
    workers = []
    try:
        for model, src, dst in [(target, "drv2a", "b2drv"), (draft, "d2w", "w2d")]:
            workers.append(subprocess.Popen([
                "./ls-worker-llamacpp", "--model", model, "--session", session,
                "--layers", "0:36" if cuda and src == "drv2a" else "0:28",
                "--first", "--last", "--chan-in", src, "--chan-out", dst,
                "--n-ctx", "2048" if cuda else "512", "--threads", "4",
                "--n-gpu-layers", "99" if cuda else "0"]))
        result = subprocess.run([
            "splice-core/zig-out/bin/splice-core", "drive", "--session", session,
            "--prompt-ids", ",".join(map(str, ids)), "--n-decode", str(n), "--timeout", "120",
            "--chans", "drv2a:u32:1x512;b2drv:u32:1x151936;d2w:u32:1x512;w2d:u32:1x512",
            "--spec-k", "4", "--drafter", "d2w:w2d", "--draft-op", "--metacontroller", mode,
        ], capture_output=True, text=True, timeout=135, check=True)
        spec = re.search(r"spec: (\d+)/(\d+) drafts accepted", result.stderr)
        assert spec and int(spec[1]) < int(spec[2]), result.stderr
        tokens = re.search(r"tokens: ([0-9 ]+)", result.stderr)
        assert tokens, result.stderr
        return list(map(int, tokens[1].split()))
    finally:
        for p in workers:
            if p.poll() is None:
                p.terminate()
            p.wait(timeout=5)
        mailbox.destroy(session)


def run(target, draft, url, option=None):
    if option not in (None, "--cuda"):
        raise ValueError("expected --cuda or no option")
    cuda = option == "--cuda"
    n = 128 if cuda else 48

    def post(path, **params):
        req = urllib.request.Request(url.rstrip("/") + path, json.dumps(params).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as response:
            return json.load(response)

    ids = post("/tokenize", content=CUDA_PROMPT if cuda else PROMPT, add_special=True, parse_special=True)["tokens"]
    ref = post("/completion", prompt=ids, n_predict=n, temperature=0,
               cache_prompt=False, return_tokens=True)["tokens"]
    assert len(ref) == n, ref
    failures = []
    for mode in (("off", "on", "online") if cuda else ("off", "on")):
        got = drive(target, draft, ids, mode, n, cuda)
        assert len(got) == n, got
        if got != ref:
            i = next(i for i, (a, b) in enumerate(zip(got, ref, strict=True)) if a != b)
            failures.append((mode, i, got[i:i+1], ref[i:i+1]))
        else:
            print(f"PASS meta={mode} {n}/{n} == standalone greedy, token[14]={got[14]}")
    assert not failures, failures


if __name__ == "__main__":
    run(*sys.argv[1:])
