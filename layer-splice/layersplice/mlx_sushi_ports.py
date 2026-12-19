# SPDX-License-Identifier: Apache-2.0
"""Sushi v1.11.1 (beamivalice/sushi #1286-#1302) ports for the MLX lsp1 worker."""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Sequence

try:
    import mlx.core as mx
except ImportError:
    mx = None

WIDE_VOCAB_GREEDY = 131_072


def is_contiguous_range(indices: Sequence[int]) -> bool:
    if len(indices) <= 1:
        return True
    base = indices[0]
    for offset, idx in enumerate(indices[1:], start=1):
        if idx != base + offset:
            return False
    return True


def mtp_draft_batch_hidden(
    hidden,
    source: Sequence[int],
    *,
    step: int,
    reuse_hidden: bool,
    row_factory,
    concat_rows,
):
    n = len(source)
    if reuse_hidden and int(getattr(hidden, "shape", [0])[0]) == n:
        return hidden, True
    if step != 0 and is_contiguous_range(source):
        start, end = source[0], source[0] + n
        return row_factory(hidden, start, end), True
    if n == 1:
        return row_factory(hidden, source[0], source[0] + 1), False
    rows = [row_factory(hidden, i, i + 1) for i in source]
    return concat_rows(rows, axis=0), False


def nax_min_m_for_bits(bits: int = 4) -> int:
    return 7 if bits == 8 else 8


def prefer_nax_matmul(m_rows: int, *, bits: int = 4, nax_hw: bool | None = None) -> bool:
    if m_rows < nax_min_m_for_bits(bits):
        return False
    if nax_hw is None:
        nax_hw = metal_nax_available()
    return nax_hw


def metal_nax_available() -> bool:
    if mx is None:
        return False
    probe = getattr(getattr(mx, "metal", None), "is_nax_available", None)
    return bool(probe()) if callable(probe) else False


@contextmanager
def metal_matmul_phase(m_rows: int, *, bits: int = 4):
    force = os.environ.get("NS_MLX_FORCE_SIMD_MATMUL", "")
    want_simd = force == "1" or (force != "0" and not prefer_nax_matmul(m_rows, bits=bits))
    prev = os.environ.get("NS_MLX_MATMUL_SIMD")
    if want_simd:
        os.environ["NS_MLX_MATMUL_SIMD"] = "1"
    try:
        yield want_simd
    finally:
        if want_simd:
            if prev is None:
                os.environ.pop("NS_MLX_MATMUL_SIMD", None)
            else:
                os.environ["NS_MLX_MATMUL_SIMD"] = prev


def greedy_lm_head_ids(normed, lm_head, *, verify_rows: bool = False):
    if mx is None:
        raise RuntimeError("mlx required")
    logits = lm_head(normed if verify_rows else normed[:, -1:, :])
    ids = mx.argmax(logits, axis=-1)
    mx.eval(ids)
    return ids, logits


def bench_wide_greedy_argmax(vocab: int = 151_936, hidden: int = 2560, iters: int = 50):
    if mx is None:
        return {"skipped": True, "reason": "no mlx"}
    import time

    try:
        rng = mx.random.key(0)
    except RuntimeError as e:
        return {"skipped": True, "reason": str(e)}
    w = mx.random.normal((vocab, hidden), key=rng)
    x = mx.random.normal((1, 1, hidden), key=rng)
    for _ in range(3):
        mx.eval(mx.argmax(x @ w.T, axis=-1))
    t0 = time.perf_counter()
    for _ in range(iters):
        mx.eval(mx.argmax(x @ w.T, axis=-1))
    ms = (time.perf_counter() - t0) * 1e3 / iters
    return {"vocab": vocab, "hidden": hidden, "iters": iters, "ms_per_greedy": round(ms, 4)}


def bench_draft_compaction(n_slots: int = 8, hidden: int = 2560, iters: int = 200):
    if mx is None:
        return {"skipped": True}
    import time

    try:
        h = mx.random.normal((n_slots, 1, hidden))
    except RuntimeError as e:
        return {"skipped": True, "reason": str(e)}
    mx.eval(h)
    src = list(range(n_slots))

    def row(hid, a, b):
        return hid[a:b]

    t0 = time.perf_counter()
    for _ in range(iters):
        out, _ = mtp_draft_batch_hidden(
            h, src, step=1, reuse_hidden=False, row_factory=row, concat_rows=mx.concatenate)
        mx.eval(out)
    cont_ms = (time.perf_counter() - t0) * 1e3 / iters

    scattered = [i * 2 for i in range(n_slots)]
    t0 = time.perf_counter()
    for _ in range(iters):
        out, _ = mtp_draft_batch_hidden(
            h, scattered, step=1, reuse_hidden=False, row_factory=row, concat_rows=mx.concatenate)
        mx.eval(out)
    scat_ms = (time.perf_counter() - t0) * 1e3 / iters

    return {
        "n_slots": n_slots,
        "contiguous_ms": round(cont_ms, 4),
        "scattered_ms": round(scat_ms, 4),
        "speedup": round(scat_ms / cont_ms, 3) if cont_ms else None,
    }


if __name__ == "__main__":
    import json
    print(json.dumps({
        "greedy": bench_wide_greedy_argmax(),
        "draft_compaction": bench_draft_compaction(),
    }, indent=2))
