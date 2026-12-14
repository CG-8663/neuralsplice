"""Standalone-arm timing for the XKV bench: stream each prompt through an
OpenAI /v1/completions endpoint and record TTFT + decode tok/s + total.

Reads the same /tmp/xkv27b-prompts.npz the bridge sweep used (fetched to
a local path first), so all three arms see identical prompts.

usage:
  python tools/xkv_standalone_time.py --base http://HOST:PORT \
      --npz prompts.npz --n-gen 256 --out arm.json
"""

import argparse
import json
import time
import urllib.request

import numpy as np


def stream_completion(base, prompt_ids, n_gen):
    # llama-server /v1/completions accepts a bare token-id list as prompt
    body = json.dumps({"prompt": [int(t) for t in prompt_ids],
                       "max_tokens": n_gen,
                       "temperature": 0, "stream": True}).encode()
    req = urllib.request.Request(base.rstrip("/") + "/v1/completions",
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    ttft = None
    n_tok = 0
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            if line == "data: [DONE]":
                break
            if ttft is None:
                ttft = time.monotonic() - t0
            try:
                d = json.loads(line[5:])
                n_tok += len(d.get("choices") or [])
            except json.JSONDecodeError:
                n_tok += 1
    total = time.monotonic() - t0
    return ttft, n_tok, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--n-gen", type=int, default=256)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    d = np.load(a.npz)
    sets = [(k, d[k]) for k in sorted(d.keys())]

    rows = []
    for i, (key, ids) in enumerate(sets):
        ttft, n_tok, total = stream_completion(a.base, ids, a.n_gen)
        rows.append({"prompt_set": key, "n_prompt_tokens": int(len(ids)),
                     "ttft_s": ttft,
                     "gen_tokens": n_tok, "total_s": total,
                     "decode_tok_s": (n_tok / (total - ttft)
                                      if ttft and total > ttft else None)})
        print(f"[{i}] ttft={ttft:.2f}s total={total:.1f}s "
              f"decode={rows[-1]['decode_tok_s']}", flush=True)

    toks = sum(r["gen_tokens"] for r in rows)
    wall = sum(r["total_s"] for r in rows)
    report = {"requests": len(rows),
              "mean_ttft_s": round(sum(r["ttft_s"] for r in rows
                                       if r["ttft_s"]) / max(1, len(rows)), 3),
              "mean_total_s": round(wall / max(1, len(rows)), 2),
              "gen_tokens": toks, "wall_s": round(wall, 1),
              "rows": rows}
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"},
                     indent=1))


if __name__ == "__main__":
    main()
