#!/usr/bin/env python3
"""MLX speculative-verify exactness probe (issue #13773).

The MLX analog of layer-splice/native/test_cuda_verify: for each
(prefix length, draft width, draft kind) row it scores the same
conditioning twice through the shipped verify engine
(specfabric.adapters.MlxVerifyGreedy):

  batched : one verify() forward over [anchor] + [drafts]; the argmax
            at row j is read under conditioning context + drafts[:j].
  serial  : one verify() call per position j with an empty draft
            window on a second engine instance — the same single-row
            decode a non-speculative request gets.

If row-conditioned logits were identical, every position's argmax
matches; a row counts identical only when all k+1 positions do. The
verify path's own top-2 margin per position is logged so near-tie
positions (the only way a 1-ULP logit difference can flip a token)
are visible instead of silent.

Draft kinds per (prefix, width):

  match    - the engine's own serial continuation (all-accept path)
  flip0    - match with position 0 replaced by a non-argmax token
  fliplast - match with the last position replaced
  random   - seeded pseudo-random tokens (mixed accept/reject)

With --bench-tokens the tool then measures the matched before/after
the launch claim needs: step() serial decode versus a draft+verify
loop (stateless prompt-lookup n-gram drafts through the same verify
engine), the emitted streams compared token-for-token.

Usage:
  python tools/mlx_verify_probe.py --model /path/to/mlx-checkpoint \
      [--prefixes 48,90,128,255] [--widths 2,3,4] [--kinds match,flip0,fliplast,random] \
      [--bench-tokens 64] [--out receipts/DATE-m1max-mlx-verify/summary.json]

Weights are not hashed (GB scale); the receipt pins the model dir,
mlx/mlx_lm versions and the probe's own source sha. Requires mlx and
mlx_lm on the host interpreter or PYTHONPATH.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_SPEC_SRC = REPO / "spec-fabric" / "src"
if _SPEC_SRC.is_dir() and str(_SPEC_SRC) not in sys.path:
    sys.path.insert(0, str(_SPEC_SRC))

# corpus for building fixed token prefixes: repetition of a neutral
# paragraph so prefixes of any length tokenize without an external file
_CORPUS = (
    "The renderer walks the scene graph once per frame. Each node carries "
    "a transform, a material handle, and a dirty flag the compositor uses "
    "to skip unchanged subtrees. Layout runs before paint; paint runs "
    "before composite; nothing downstream may read a dirty flag without "
    "clearing it first. "
)


def _self_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def _model_pin(model_dir: str) -> dict:
    p = Path(model_dir)
    pin = {"model_dir": str(p), "exists": p.is_dir()}
    try:
        cfg = json.loads((p / "config.json").read_text())
        pin["config"] = {k: cfg.get(k) for k in
                         ("model_type", "num_hidden_layers", "hidden_size",
                          "num_key_value_heads", "vocab_size")
                         if k in cfg}
    except OSError:
        pin["config"] = None
    try:
        import mlx  # noqa: PLC0415
        pin["mlx_version"] = getattr(mlx, "__version__", "?")
        import mlx_lm  # noqa: PLC0415
        pin["mlx_lm_version"] = getattr(mlx_lm, "__version__", "?")
    except ImportError as e:
        pin["mlx_import_error"] = str(e)
    return pin


def _prefix_ids(tok, n: int) -> list[int]:
    text = _CORPUS * (n // 32 + 2)
    ids = tok.encode(text)
    return ids[:n]


def _serial_prefix(engine, context: list[int], k: int) -> list[int]:
    """The engine's own greedy continuation: drafts that all accept."""
    ctx = list(context)
    out = []
    for _ in range(k):
        t = engine.step(ctx)
        out.append(t)
        ctx.append(t)
    return out


def _offargmax(engine, context: list[int], drafted: list[int],
               j: int, vocab: int) -> list[int]:
    """A draft identical to `drafted` except position j, replaced by a
    token the engine will not argmax at that spot (top-2 tells us the
    runner-up; any other id is a guaranteed reject)."""
    amax, top2 = engine.verify(context, drafted[:j] or [])
    correct = int(amax[-1])
    row = top2[-1] if top2 else {}
    wrong = next((int(t) for t in row if int(t) != correct), None)
    if wrong is None:
        wrong = (correct + 1) % vocab
    d = list(drafted)
    d[j] = wrong
    return d


def _serial_argmax(engine, context: list[int], drafted: list[int],
                   j: int) -> tuple[int, dict]:
    """Reference: argmax (and top-2) at verify-row j computed serially,
    i.e. a single-row verify conditioned on context + drafts[:j]."""
    amax, top2 = engine.verify(list(context) + list(drafted[:j]), [])
    return int(amax[0]), (top2[0] if top2 else {})


def probe_row(eng_batch, eng_serial, context, drafted):
    """One probe row: batched verify argmaxes vs serial argmaxes under
    identical conditioning. Returns per-position detail."""
    amax, top2 = eng_batch.verify(context, drafted)
    positions = []
    identical = True
    min_margin = None
    for j in range(len(drafted) + 1):
        ref, ref_top2 = _serial_argmax(eng_serial, context, drafted, j)
        got = int(amax[j])
        margin = None
        row = top2[j] if j < len(top2) else {}
        vals = sorted(row.values(), reverse=True)
        if len(vals) >= 2:
            margin = round(vals[0] - vals[1], 6)
        match = got == ref
        identical &= match
        if margin is not None:
            min_margin = margin if min_margin is None else min(min_margin, margin)
        positions.append({"j": j, "batched": got, "serial": ref,
                          "match": match, "margin": margin})
    return {"identical": identical, "min_margin": min_margin,
            "positions": positions, "drafted": list(drafted)}


def ngram_draft(history: list[int], k: int, max_n: int = 3) -> list[int]:
    """Stateless prompt-lookup draft (same scheme ls_bench's specsplit
    arm uses): longest prior occurrence of the tail pattern, emit its
    continuation."""
    for n in range(min(max_n, len(history) - 1), 0, -1):
        tail = history[-n:]
        for i in range(len(history) - n - 1, -1, -1):
            if history[i:i + n] == tail:
                return history[i + n:i + n + k]
    return []


def bench(eng_serial, eng_batch, context, n_tokens, n_draft):
    """Before/after on the same context: serial step() decode versus a
    draft+verify loop. Emitted ids are always the verify engine's own
    argmax stream, so parity vs the serial arm is the correctness gate."""
    t0 = time.perf_counter()
    serial_tokens, ctx = [], list(context)
    for _ in range(n_tokens):
        t = eng_serial.step(ctx)
        serial_tokens.append(t)
        ctx.append(t)
    serial_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    spec_tokens, committed = [], list(context)
    offered = accepted = 0
    while len(spec_tokens) < n_tokens:
        drafts = ngram_draft(committed, n_draft)
        amax, _top2 = eng_batch.verify(committed, drafts)
        offered += len(drafts)
        m = 0
        for j, d in enumerate(drafts):
            if int(amax[j]) == d:
                m += 1
            else:
                break
        accepted += m
        emitted = [int(x) for x in amax[:m + 1]]
        spec_tokens.extend(emitted)
        committed.extend(emitted)
    spec_s = time.perf_counter() - t0
    spec_tokens = spec_tokens[:n_tokens]
    return {
        "serial_tokens": serial_tokens, "spec_tokens": spec_tokens,
        "token_parity": spec_tokens == serial_tokens,
        "serial_s": round(serial_s, 3), "spec_s": round(spec_s, 3),
        "serial_tok_s": round(n_tokens / max(serial_s, 1e-9), 2),
        "spec_tok_s": round(n_tokens / max(spec_s, 1e-9), 2),
        "speedup": round(serial_s / max(spec_s, 1e-9), 3),
        "offered": offered, "accepted": accepted,
        "n_decode": n_tokens, "n_draft": n_draft,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--prefixes", default="48,90,128,255")
    ap.add_argument("--widths", default="2,3,4")
    ap.add_argument("--kinds", default="match,flip0,fliplast,random")
    ap.add_argument("--seed", type=int, default=13773)
    ap.add_argument("--bench-tokens", type=int, default=0)
    ap.add_argument("--n-draft", type=int, default=4)
    ap.add_argument("--prompt-prefix", type=int, default=64,
                    help="context length for the bench arm")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from specfabric.adapters import MlxVerifyGreedy  # noqa: PLC0415

    prefixes = [int(x) for x in args.prefixes.split(",")]
    widths = [int(x) for x in args.widths.split(",")]
    kinds = args.kinds.split(",")
    rng = random.Random(args.seed)

    pin = _model_pin(args.model)
    cfg = pin.get("config") or {}
    vocab = int(cfg.get("vocab_size") or 151936)

    eng_b = MlxVerifyGreedy(args.model, vocab, 0)
    eng_s = MlxVerifyGreedy(args.model, vocab, 0)
    tok = getattr(eng_b, "_tokenizer", None)

    rows = []
    n_ident = 0
    t_start = time.perf_counter()
    for L in prefixes:
        context = _prefix_ids(tok, L)
        for w in widths:
            match_drafts = _serial_prefix(eng_s, context, w)
            for kind in kinds:
                if kind == "match":
                    drafts = list(match_drafts)
                elif kind == "flip0":
                    drafts = _offargmax(eng_s, context, match_drafts, 0, vocab)
                elif kind == "fliplast":
                    drafts = _offargmax(eng_s, context, match_drafts,
                                        w - 1, vocab)
                elif kind == "random":
                    drafts = [rng.randrange(vocab) for _ in range(w)]
                else:
                    ap.error(f"unknown draft kind {kind}")
                row = probe_row(eng_b, eng_s, context, drafts)
                row.update(prefix=L, width=w, kind=kind)
                n_ident += int(row["identical"])
                rows.append(row)
                print(f"prefix={L} width={w} {kind}: "
                      f"{'IDENT' if row['identical'] else 'DIFF'} "
                      f"min_margin={row['min_margin']}", flush=True)

    margins = [r["min_margin"] for r in rows if r["min_margin"] is not None]
    report = {
        "tool": Path(__file__).name,
        "tool_sha16": _self_sha(),
        "engine": "omarchy-mlx",
        "adapter": "specfabric.adapters.MlxVerifyGreedy",
        "rows": len(rows),
        "identical": n_ident,
        "min_margin": min(margins) if margins else None,
        "detail": rows,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        **pin,
    }

    if args.bench_tokens:
        context = _prefix_ids(tok, args.prompt_prefix)
        report["bench"] = bench(eng_s, eng_b, context,
                                args.bench_tokens, args.n_draft)
        b = report["bench"]
        print(f"bench: serial {b['serial_tok_s']} tok/s vs spec "
              f"{b['spec_tok_s']} tok/s ({b['speedup']}x), "
              f"offered={b['offered']} accepted={b['accepted']} "
              f"parity={b['token_parity']}", flush=True)
        report["offered"] = b["offered"]
        report["accepted"] = b["accepted"]

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    print(f"ROWS {n_ident}/{len(rows)} identical")
    return 0 if n_ident == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
