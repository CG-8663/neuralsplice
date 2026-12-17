"""Same-host XKV ABBA parity + timing harness (agent; extends the agent 48K script).

Runs a loopback XKV pair (remote handoff leg: fetch -> import -> greedy decode
on imported KV; local cold leg: chunked prefill into a fresh prompt cache ->
greedy decode) in a caller-chosen order, records the top-K logits behind every
generated token on BOTH decode paths, audits exact token-ID parity for every
remote/local pair, and flags exact 0.0 logit ties (margin <= TIE_EPS) so a
greedy tie flip is proven from the logits, not inferred.

Remote legs need a prefill node serving on ADDR:

    LD_LIBRARY_PATH=<llama.cpp-cuda-bin> XKV_NCTX=66560 XKV_NUBATCH=1024 \
    XKV_NGL=99 XKV_THREADS=8 GGML_CUDA_NO_PINNED=1 \
    python -m xkv.engines.llama_serve serve ...   (or agent-serve.py)

GGML_CUDA_NO_PINNED=1 skips the cudaHostRegister of the whole KV span in
ggml_cuda_batch_copy_mapping; the ordered-copy fallback serves resident at
9298 MiB on a 16 GB RTX 5060 Ti at NCTX=66560.

Local legs: LOCAL_STEP bounds the prefill chunk length. On m1max-host's Asahi
Vulkan path a single device BO cannot exceed the ~4 GiB USC window; at
LOCAL_STEP=2048 a 65536-token prefill requests a 4026531840-byte buffer and
vkAllocateMemory fails with VK_ERROR_OUT_OF_DEVICE_MEMORY. LOCAL_STEP=512
keeps every transient ~<=1 GiB. Chunked prefill is numerically identical
(same KV, same logits), so the parity gate is unaffected.

Env:
  MODEL      HF snapshot dir         (default: $HF cache Qwen3-0.6B snapshot)
  XKV_PKG    path to the xkv package (default: $HOME/src/xkv-agent)
  ADDR       host:port               (default: 127.0.0.1:47621)
  PROMPT     u32 token file          (default: /tmp/agent-prompt64k.u32)
  N_GEN      greedy tokens           (default: 24)
  LEGS       e.g. RLLR for ABBA      (default: RLLR)
  LOCAL_STEP prefill chunk tokens    (default: 512)
  TIE_EPS    margin <= eps is a tie  (default: 0.0)
  TOPK       logits kept per step    (default: 5)

Prints `RESULT <json>` on stdout.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_pkg = os.environ.get("XKV_PKG", str(Path.home() / "src" / "xkv-agent"))
if os.path.isdir(_pkg):
    sys.path.insert(0, _pkg)

try:
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    from xkv import node
    from xkv.engines import mlx_cache
    from xkv.engines.mlx_decode import MlxDecoder
except ImportError:
    # cmp_pair/tie_audit stay importable for unit tests on hostless CI.
    mx = None

HF = os.environ.get(
    "MODEL",
    str(
        Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B"
        / "snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
    ),
)
ADDR = tuple(os.environ.get("ADDR", "127.0.0.1:47621").rsplit(":", 1))
ADDR = (ADDR[0], int(ADDR[1]))
PROMPT = os.environ.get("PROMPT", "/tmp/agent-prompt64k.u32")
N_GEN = int(os.environ.get("N_GEN", "24"))
LEGS = os.environ.get("LEGS", "RLLR")  # ABBA
LOCAL_STEP = int(os.environ.get("LOCAL_STEP", "512"))
TIE_EPS = float(os.environ.get("TIE_EPS", "0.0"))  # margin <= eps is a tie
TOPK = int(os.environ.get("TOPK", "5"))


def decode_capture(model, cache, feed, n: int, step: int):
    """greedy() clone that also records top-K (ids, logits) per generated token.

    feed: token ids consumed before generation (prompt for local, [first] for
    remote). Returns (tokens, margins, tops) with tops[i] = (ids, logits) for
    the step that produced tokens[i]."""
    x = list(feed)
    while len(x) > step:
        model(mx.array(x[:step])[None], cache=cache)
        mx.eval([c.state for c in cache])
        x = x[step:]
    tokens, margins, tops = [], [], []
    for _ in range(n):
        logits = model(mx.array(x)[None], cache=cache)[0, -1]
        mx.eval(logits)
        arr = np.asarray(logits.tolist(), dtype=np.float64)
        part = np.argpartition(arr, -TOPK)[-TOPK:]
        order = part[np.argsort(-arr[part], kind="stable")]
        tops.append((order.tolist(), arr[order].tolist()))
        tokens.append(int(arr.argmax()))  # mx.argmax semantics: first max index
        margins.append(float(arr[order[0]] - arr[order[1]]))
        x = [tokens[-1]]
    return tokens, margins, tops


def remote_leg(eng, ids, n: int):
    t0 = time.perf_counter()
    seq, _desc_t = node.fetch(ADDR, ids)
    cache_r = mlx_cache.from_sequence(seq, eng.dtype)
    mx.eval([c.state for c in cache_r])
    first = int(seq.desc.next_token)
    rt, rm, rtop = decode_capture(eng.model, cache_r, [first], n - 1, eng.step)
    out = {
        "tokens": [first, *rt],
        "margins": [None, *rm],
        "tops": [None, *rtop],  # token 0 was supplied by the prefill node
        "total_s": round(time.perf_counter() - t0, 3),
    }
    del seq, cache_r
    mx.clear_cache()
    return out


def local_leg(eng, ids, n: int):
    t0 = time.perf_counter()
    cache_l = make_prompt_cache(eng.model)
    lt, lm, ltop = decode_capture(eng.model, cache_l, [int(t) for t in ids], n, LOCAL_STEP)
    out = {
        "tokens": lt,
        "margins": lm,
        "tops": ltop,
        "total_s": round(time.perf_counter() - t0, 3),
    }
    del cache_l
    mx.clear_cache()
    return out


def tie_audit(leg):
    """Indices where top1-top2 margin is an exact tie (<= TIE_EPS)."""
    return [i for i, m in enumerate(leg["margins"]) if m is not None and m <= TIE_EPS]


def cmp_pair(r, l, n: int):
    diffs = [i for i, (a, b) in enumerate(zip(r["tokens"], l["tokens"])) if a != b]
    resync = next((i for i in range((diffs[0] + 1) if diffs else n, n)
                   if r["tokens"][i] == l["tokens"][i]), None) if diffs else None
    entry = {"tokens_equal": not diffs and len(r["tokens"]) == len(l["tokens"]),
             "n_diff": len(diffs), "first_difference": diffs[0] if diffs else None,
             "resync_at": resync, "divergences": []}
    for i in diffs:
        d = {"index": i, "remote_token": r["tokens"][i], "local_token": l["tokens"][i]}
        for side, run in (("remote", r), ("local", l)):
            top = run["tops"][i] if i < len(run["tops"]) else None
            d[side] = {
                "margin": run["margins"][i] if i < len(run["margins"]) else None,
                "top5_ids": top[0] if top else None,
                "top5_logits": [round(v, 4) for v in top[1]] if top else None,
            }
        entry["divergences"].append(d)
    return entry


def main() -> int:
    if mx is None:
        sys.exit("mlx / mlx-lm / xkv engine stack required for live legs")
    eng = MlxDecoder.load(HF, "float16")
    ids = np.fromfile(PROMPT, dtype="<u4").astype(np.int64)
    report = {
        "prompt_tokens": int(len(ids)),
        "n_gen": N_GEN,
        "legs": LEGS,
        "local_step": LOCAL_STEP,
        "runs": [],
    }
    for k, leg in enumerate(LEGS):
        fn = remote_leg if leg == "R" else local_leg
        print(f"[abba] leg {k} {leg} start {time.strftime('%H:%M:%S')}", flush=True)
        run = fn(eng, ids, N_GEN)
        run["leg"] = leg
        run["ties"] = tie_audit(run)
        print(f"[abba] leg {k} {leg} done total={run['total_s']}s ties={run['ties']}", flush=True)
        report["runs"].append(run)

    remotes = [r for r in report["runs"] if r["leg"] == "R"]
    locals_ = [r for r in report["runs"] if r["leg"] == "L"]
    report["pairs"] = [cmp_pair(r, l, N_GEN) for r in remotes for l in locals_]
    report["remote_totals_s"] = [r["total_s"] for r in remotes]
    report["local_totals_s"] = [l["total_s"] for l in locals_]
    report["all_ties"] = {"remote": {i: r["ties"] for i, r in enumerate(remotes)},
                          "local": {i: l["ties"] for i, l in enumerate(locals_)}}
    print("RESULT " + json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
