"""Run under flock on an idle GPU. Input: two or more comma-separated token-ID prompts, one per line."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from layersplice.splice_cli import find_strata_tokenizer
from layersplice.strata_tokenizer_srv import StrataTokenizer

LENGTHS = (8192, 65536, 131072, 240000)
GEN = 192
PREFILL = re.compile(r"prefill pos=(\d+) reused=(\d+) ms=([\d.]+)")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parity(cached, fresh, reused):
    require(reused > 0, "the cached request replayed the full prompt")
    require(cached == fresh, f"cached and fresh tokens differ: {len(cached)} vs {len(fresh)} tokens")
    require(len(cached) == GEN, f"short completion: {len(cached)}/{GEN}")


def controls():
    ids = list(range(GEN))
    parity(ids, ids, 1)
    for bad, reused in (([*ids[:-1], -1], 1), (ids[:-1], 1), (ids, 0)):
        try:
            parity(bad, ids, reused)
        except ValueError:
            continue
        raise AssertionError("negative control passed")
    print('zero reuse, short output and changed token rejected; gate_caught: true')


def exercise(url, model, prompts, log, smoke, tokenizer):
    def http(path, body=None):
        data = json.dumps(body).encode() if body else None
        return urlopen(Request(url + path, data, {"Content-Type": "application/json"}), timeout=300)

    def complete(ids, count=GEN, root=None):
        payload = dict(model=model, prompt_token_ids=ids, temperature=0, max_tokens=count)
        if root:
            payload.update(root)
        start = time.monotonic()
        with http("/v1/completions", payload) as response:
            result = json.load(response)
        wall = time.monotonic() - start
        rows = PREFILL.findall(log.read())
        require(rows and int(rows[-1][0]) == len(ids), f"no matching worker prefill: {rows}")
        require(result["usage"]["prompt_tokens"] == len(ids), "truncated input")
        tokens = result["choices"][0]["token_ids"]
        return tokens, int(rows[-1][1]), float(rows[-1][2]) / 1000, wall, result.get("timings")

    with http("/health") as response:
        print(json.load(response), flush=True)
    subprocess.run(["splice", "doctor", "--url", url], check=True, timeout=30)
    chat = dict(model=model, messages=[dict(role="user", content="List the first five primes.")],
                max_tokens=32, temperature=0, stream=True)
    with http("/v1/chat/completions", chat) as response:
        events = [line.strip() for line in response if line.startswith(b"data:")]
    require(len(events) > 1 and events.count(b"data: [DONE]") == 1, "incomplete stream")
    log.read()
    try:
        complete([1] * 262144, 1)
    except HTTPError as exc:
        require(exc.code == 400 and b"context_length_exceeded" in exc.read(), "unexpected refusal")
    else:
        raise AssertionError("prompt filled the entire context")

    p, q = prompts[:2]
    prefix = (p * (4096 // len(p) + 1))[:4096]
    root = dict(session="q4-test", root_prefix=len(prefix), root_epoch=1)
    a = complete(prefix + p, root=root)
    b = complete(prefix + q, root=root)
    require(a[4]["snapped"] and b[4]["restored"] and b[4]["prompt_n"] == len(q), "root miss")
    reseed = complete(prefix + q, root={**root, "root_epoch": 2})
    require(reseed[4]["snapped"] and not reseed[4]["restored"], "epoch did not evict root")
    fresh_branch = complete(prefix + q)
    require(not fresh_branch[1], "explicit root escaped session")
    parity(b[0], fresh_branch[0], b[1])
    print("stream [DONE]=1, 262144 refused, epoch evicted, explicit root", b[4], flush=True)
    def evict_prompts():
        for i in range(16):
            complete([1000 + i, 7], 1)

    cold = float("inf")
    filler = [token for row in prompts for token in row if token < 248044]
    require(filler, "no text tokens in the Qwen4 prompts")
    header = tokenizer.tokenize("<|im_start|>user\nReference material:\n")
    question = tokenizer.tokenize(
        "\nWrite a detailed 100-item checklist for testing this material. Give two sentences per item."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n")
    turn = tokenizer.tokenize("<|im_end|>\n" + tokenizer.apply_template([
        dict(role="user", content="Write 100 more test cases. Include the expected result for each case.")
    ]))
    for n in LENGTHS[:1] if smoke else LENGTHS:
        pad = n - len(header) - len(question)
        require(pad > 0, "question exceeds context")
        seed = header + (filler * (pad // len(filler) + 1))[:pad] + question
        evict_prompts()
        generated, cold_reuse, cold, _, _ = complete(seed)
        require(not cold_reuse and len(generated) == GEN,
                f"invalid cold run: context={n}, reused={cold_reuse}, generated={len(generated)}")
        follow = seed + generated + turn
        cached, reused, warm, wall, _ = complete(follow)
        require(n - 4096 < reused <= n, f"expected resident prefix, got {reused}/{n}")
        evict_prompts()
        fresh, fresh_reuse, _, fresh_wall, _ = complete(follow)
        require(not fresh_reuse, "fresh comparison was a cache hit")
        parity(cached, fresh, reused)
        print(json.dumps(dict(context=n, reused=reused, cold_prefill_s=cold, cached_prefill_s=warm,
                              cached_wall_s=wall, fresh_wall_s=fresh_wall, identical_tokens=len(fresh),
                              ids_sha256=hashlib.sha256(json.dumps(fresh).encode()).hexdigest())), flush=True)
    with http("/v1/splice/stats") as response:
        stats = json.load(response)
    print(json.dumps({k: stats[k] for k in ("spec", "managed", "respawn_fails")}), flush=True)
    require(stats["spec"]["offered"] > 0 and stats["spec"]["accepted"] > 0, "no accepted drafts")
    require(stats["respawn_fails"] == 0, "worker respawn failed")
    if not smoke:
        require(cold <= 60, f"240K cold prefill took {cold:.3f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--negative-control", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="8K only, no 240K performance verdict")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--port", type=int, default=18264)
    args = parser.parse_args()
    if args.negative_control:
        return controls()
    if not args.model or not args.prompts:
        parser.error("--model and --prompts are required")
    rows = [list(map(int, row.split(','))) for row in args.prompts.read_text().splitlines() if row.strip()]
    require(len(rows) >= 2 and min(map(len, rows)) >= 2, "need two nontrivial prompts")
    path = find_strata_tokenizer(str(args.model))
    if not path:
        parser.error("need tokenizer.json beside the model")
    tokenizer = StrataTokenizer(Path(path))
    url = f"http://127.0.0.1:{args.port}"
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["splice", "up", str(args.model), "--port", str(args.port)]
        with subprocess.Popen(cmd, env=dict(os.environ, TMPDIR=tmp), stderr=subprocess.PIPE, text=True) as proc:
            try:
                assert proc.stderr is not None
                for line in proc.stderr:
                    if line.strip().startswith("door:"):
                        break
                    print(line.rstrip(), flush=True)
                else:
                    raise RuntimeError("splice exited before readiness")
                log, = Path(tmp).glob("splice-*/stage0.log")
                with log.open() as worker:
                    exercise(url, args.model.stem, rows, worker, args.smoke, tokenizer)
            except Exception:
                for path in Path(tmp).glob("splice-*/*.log"):
                    print(path.name, path.read_text(errors="replace")[-900:])
                raise
            finally:
                proc.terminate()
                proc.wait(timeout=30)


if __name__ == "__main__":
    main()
