"""Real-prose ABBA: replay a real-prompt corpus through live NeuralSplice doors
(or standalone engine endpoints) under different serving arms and report
per-arm throughput + token-level parity vs a reference arm.

Kill-shots #2/#3: no sleepUs mocks, no 3-token synthetic loops. Every
request is a real HumanEval/GSM8K/ShareGPT prompt at greedy decoding.

Corpus: JSONL, one {"id", "prompt", "max_tokens"} per line. Build it with
tools/make_real_corpus.py.

Arms: named door/engine URLs, e.g.
    --arm mono=http://127.0.0.1:8401
    --arm llamacpp-draft=http://127.0.0.1:8080
    --arm static-k4=http://127.0.0.1:8401
Each arm runs the same prompt ids in ABBA-interleaved blocks
(block = --block prompts, order A,B,B,A per block pair) so drift lands
evenly across arms.

Report (JSON): per arm {requests, gen_tokens, wall_s, tok_s, ttft_p50_ms,
tok_s_per_request_p50}, plus "parity_vs_<ref>": fraction of prompts whose
completion text is identical to the reference arm's (greedy determinism
check — engines differ so 1.00 is not required; report it, don't gate).

usage:
  python tools/real_prose_abba.py --corpus corpus.jsonl \
      --arm mono=http://127.0.0.1:8401 --arm mc=http://127.0.0.1:8402 \
      --ref mono --n 200 --out report.json
"""

import argparse
import concurrent.futures
import hashlib
import json
import statistics
import time
import urllib.request


def post(url, prompt, max_tokens, timeout=600):
    """One buffered /v1/completions call -> (text, n_completion, wall_s).

    TTFT for buffered mode is not separable; callers that need it use
    stream=True servers — we record request wall time and server-reported
    usage when present."""
    body = json.dumps({
        "prompt": prompt, "max_tokens": max_tokens,
        "temperature": 0, "stream": False,
    }).encode()
    t0 = time.monotonic()
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/completions", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    wall = time.monotonic() - t0
    text = d["choices"][0]["text"]
    if not isinstance(text, str) or not text:
        raise ValueError("no completion text for parity comparison")
    usage = d.get("usage") or {}
    n_tok = usage.get("completion_tokens")
    est = n_tok is None
    if est:
        n_tok = max(1, len(text) // 4)
    return text, n_tok, wall, est


def run_arm(name, url, prompts, workers):
    out = {}
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(post, url, p["prompt"], p["max_tokens"]): p["id"]
                for p in prompts}
        for f in concurrent.futures.as_completed(futs):
            pid = futs[f]
            try:
                text, n_tok, wall, est = f.result()
                out[pid] = {"text": text, "tokens": n_tok, "wall_s": wall,
                            "tokens_estimated": est}
            except Exception as e:  # noqa: BLE001 - record, don't die
                out[pid] = {"error": str(e)[:200]}
    return out


def arm_stats(res):
    ok = [r for r in res.values() if "text" in r]
    toks = sum(r["tokens"] for r in ok)
    wall = sum(r["wall_s"] for r in ok)
    per = [r["tokens"] / r["wall_s"] for r in ok if r["wall_s"] > 0]
    return {
        "requests": len(res), "errors": len(res) - len(ok),
        "gen_tokens": toks, "wall_s": round(wall, 2),
        # len(text)//4 estimates, not usage.completion_tokens, when a
        # server omits usage; tok_s over them is not a measured rate.
        "tokens_estimated": sum(1 for r in ok if r.get("tokens_estimated")),
        "tok_s": round(toks / wall, 2) if wall else None,
        "tok_s_per_request_p50": (
            round(statistics.median(per), 2) if per else None),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--arm", action="append", required=True,
                    help="name=url (repeat; order = ABBA arm order)")
    ap.add_argument("--ref", help="arm name for text-parity reporting")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--block", type=int, default=25)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    corpus = [json.loads(l) for l in open(a.corpus) if l.strip()][:a.n]
    arms = dict(x.split("=", 1) for x in a.arm)
    names = list(arms)

    # ABBA: every prompt runs on every arm; arm order alternates per
    # block (A,B / B,A) so thermal/drift lands evenly across arms.
    results = {n: {} for n in names}
    blocks = [corpus[i:i + a.block] for i in range(0, len(corpus), a.block)]
    for bi, block in enumerate(blocks):
        arm_order = names if bi % 2 == 0 else names[::-1]
        for arm in arm_order:
            print(f"[abba] block {bi} arm {arm}: {len(block)} prompts",
                  flush=True)
            results[arm].update(run_arm(arm, arms[arm], block, a.workers))

    report = {"arms": {n: arm_stats(r) for n, r in results.items()},
              "n_prompts": len(corpus), "block": a.block}
    if a.ref and a.ref in results:
        ref = results[a.ref]
        report[f"parity_vs_{a.ref}"] = {
            n: (round(sum(1 for pid, rr in r.items()
                          if "text" in rr
                          and ref.get(pid, {}).get("text") == rr["text"])
                      / max(1, sum(1 for rr in r.values() if "text" in rr)), 4))
            for n, r in results.items() if n != a.ref}

    report["text_sha256"] = {
        n: hashlib.sha256("".join(sorted(
            f"{pid}:{r.get('text','')}" for pid, r in res.items())
            ).encode()).hexdigest()[:16]
        for n, res in results.items()}

    with open(a.out, "w") as f:
        json.dump({"report": report, "results": results}, f, indent=1)
    print(json.dumps(report["arms"], indent=1))


if __name__ == "__main__":
    main()
