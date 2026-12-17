"""Standalone MLX arm (BP) for the agent ABBA matrix. Runs on the decode host.

Loads one model, sweeps the prompt lengths with the same rotation discipline,
and writes a receipt the container harness merges under arm "BP".

  python bp_mlx.py MODEL PROMPTS.npz N_GEN REPEAT OUT.json

Timings: prefill_s (prompt forward), ttft_s (prefill + first token), wall_s
(full generate). Deterministic: temperature 0 via greedy argmax.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np


def main():
    from mlx_lm.generate import stream_generate
    from mlx_lm.utils import load

    model_path, prompts_path, n_gen, repeat, out = sys.argv[1:6]
    n_gen, repeat = int(n_gen), int(repeat)
    model, tokenizer = load(model_path)
    args = model.args
    unpadded = (
        getattr(model, "unpadded_vocab_size", None)
        or getattr(args, "unpadded_vocab_size", None)
        or getattr(getattr(args, "text", None), "unpadded_vocab_size", None)
        or getattr(args, "vocab_size", None)
    )

    sets = np.load(prompts_path)
    lengths = sorted(int(k[1:]) for k in sets.files)
    warm = sets[f"n{lengths[0]}"]

    def one(tokens, n):
        toks = [int(t) for t in tokens]
        t0 = time.perf_counter()
        ttft = None
        out_ids = []
        for resp in stream_generate(
            model, tokenizer, toks, max_tokens=n, sampler=None,
        ):
            if ttft is None:
                ttft = time.perf_counter() - t0
            out_ids.append(resp.token)
        return {"prefill_s": ttft, "ttft_s": ttft, "wall_s": time.perf_counter() - t0,
                "tokens": out_ids[:n], "unpadded": bool(unpadded)}

    one(warm, 4)  # warm-up, not recorded
    runs = {}
    for n in lengths:
        tokens = sets[f"n{n}"]
        best = None
        for rep in range(repeat):
            r = one(tokens, n_gen)
            if best is None or r["wall_s"] < best["wall_s"]:
                best = r
        runs[str(n)] = best
        print(f"BP n={n}: wall {best['wall_s']:.2f}s ttft {best['ttft_s']:.2f}s", flush=True)
    Path(out).write_text(json.dumps(runs, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
