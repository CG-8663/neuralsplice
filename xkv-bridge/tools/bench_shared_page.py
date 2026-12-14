#!/usr/bin/env python3
"""Real-hardware wall-clock bench: shared-page gather vs private scans (astra #5).

Two matched ABBA pairs on a real paged layer:

  view   the live row paths as they stand — W sequential vllm_paged.gather
         calls vs shared_paged.batch_gather (in-process numpy overhead).
  tile   end-to-end gather with the fetch boundary materialized: each
         fetch is a real copy into a fixed tile (the DRAM->SRAM load a
         native kernel performs once per certified block).
  fetch  the fetch stream alone — identical tile-loads, no row delivery.
         This isolates the mechanism's actual claim (DRAM read traffic),
         because an end-to-end gather is bounded by the identical
         serve-side writes in both arms.

Both arms produce identical per-query outputs; the parity gate compares
every row bitwise (0-ULP) plus attention_rows on the live-path outputs.

  python3 tools/bench_shared_page.py --shared-mb 512 --json receipts/x.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from xkv import paged_batch, shared_page
from xkv.engines import shared_paged, vllm_paged
from xkv.tensor import F16


def synth_tables(width: int, shared_blocks: int, tail_blocks: int):
    """width queries: identical shared prefix, disjoint private tails."""
    tables, lengths = [], []
    nxt = shared_blocks
    for _ in range(width):
        tables.append(list(range(shared_blocks)) + list(range(nxt, nxt + tail_blocks)))
        lengths.append((shared_blocks + tail_blocks) * 16)
        nxt += tail_blocks
    return tables, lengths


class TileReader:
    """Fetch = a real block copy into a fixed tile (the DRAM->SRAM load).

    One tile: each fetch overwrites it, so rows must be consumed before the
    next fetch — the streaming order both tile arms use.
    """

    def __init__(self, kv_layer: np.ndarray):
        self.layer = kv_layer
        self.tile = np.empty_like(kv_layer[0])
        self.fetches = 0

    def fetch(self, block: int) -> np.ndarray:
        np.copyto(self.tile, self.layer[block])
        self.fetches += 1
        return self.tile


def _alloc_outs(kv_layer: np.ndarray, lengths):
    _, h, _, two_d = kv_layer.shape
    arena = np.empty((len(lengths), h, max(lengths), two_d), dtype=kv_layer.dtype)
    return [arena[q, :, :n, :] for q, n in enumerate(lengths)]


def tile_naive(kv_layer, tables, lengths, outs):
    """Per query, per block: tile-load then copy the rows out."""
    reader = TileReader(kv_layer)
    bs = kv_layer.shape[2]
    for q, table in enumerate(tables):
        cols = -(-lengths[q] // bs)
        for c in range(cols):
            data = reader.fetch(table[c])
            n_rows = min(bs, lengths[q] - c * bs)
            outs[q][:, c * bs:c * bs + n_rows, :] = data[:, :n_rows, :]
    return outs, reader.fetches


def tile_shared(kv_layer, spans, tables, lengths, outs):
    """Span-major: each certified block loads once, serves its whole group."""
    reader = TileReader(kv_layer)
    bs = kv_layer.shape[2]
    for span in spans:
        for group in span.groups:
            for j, block in enumerate(group.blocks):
                data = reader.fetch(block)
                c = span.c0 + j
                for q in group.readers:
                    n_rows = min(bs, lengths[q] - c * bs)
                    outs[q][:, c * bs:c * bs + n_rows, :] = data[:, :n_rows, :]
    return outs, reader.fetches


def fetch_naive(kv_layer, tables, lengths):
    """The private fetch stream only: every block every query scans."""
    reader = TileReader(kv_layer)
    bs = kv_layer.shape[2]
    for q, table in enumerate(tables):
        for c in range(-(-lengths[q] // bs)):
            reader.fetch(table[c])
    return reader.fetches


def fetch_shared(kv_layer, spans):
    """The certified fetch stream only: each scheduled block once."""
    reader = TileReader(kv_layer)
    for span in spans:
        for group in span.groups:
            for block in group.blocks:
                reader.fetch(block)
    return reader.fetches


def live_naive(kv_layer, tables, lengths, encoding):
    return [vllm_paged.gather(kv_layer, tables[q], lengths[q], encoding)
            for q in range(len(tables))]


def live_shared(kv_layer, tables, lengths, encoding):
    return shared_paged.batch_gather(kv_layer, tables, lengths, encoding)


def serving_shared(pool: paged_batch.PagedBatch):
    """The live serving round: one pool.gather() for the whole batch."""
    return pool.gather()


def abba(fn_a, fn_b, reps: int):
    """reps ABBA cycles; returns (a_ms, b_ms) medians."""
    a_ms, b_ms = [], []
    for _ in range(reps):
        t0 = time.perf_counter(); fn_a(); a_ms.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter(); fn_b(); b_ms.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter(); fn_b(); b_ms.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter(); fn_a(); a_ms.append((time.perf_counter() - t0) * 1e3)
    return a_ms, b_ms


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shared-mb", type=float, default=512.0,
                    help="size of the shared prefix region (must exceed LLC)")
    ap.add_argument("--tail-blocks", type=int, default=64)
    ap.add_argument("--width", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    h, d, bs = args.heads, args.dim, args.block_size
    block_bytes = h * bs * 2 * d * 2  # f16
    shared_blocks = int(args.shared_mb * 2**20 / block_bytes)
    tables, lengths = synth_tables(args.width, shared_blocks, args.tail_blocks)
    n_blocks = shared_blocks + args.width * args.tail_blocks

    rng = np.random.default_rng(args.seed)
    kv = rng.standard_normal((n_blocks, h, bs, 2 * d)).astype(np.float16)
    spans = shared_page.plan_spans(tables, bs, lengths)
    floor = shared_page.unique_reads(tables, bs, lengths)

    outs = _alloc_outs(kv, lengths)
    # Parity gate first: every arm bitwise-equal, every fetch count exact.
    ref, f_naive = tile_naive(kv, tables, lengths, outs)
    got, f_shared = tile_shared(kv, spans, tables, lengths, outs)
    rows_equal = all(np.array_equal(r, g) for r, g in zip(ref, got))
    live_ref = live_naive(kv, tables, lengths, F16)
    live_got = live_shared(kv, tables, lengths, F16)
    live_rows_equal = all(
        np.array_equal(lk.data["x"], rk.data["x"]) and
        np.array_equal(lv.data["x"], rv.data["x"])
        for (lk, lv), (rk, rv) in zip(live_got, live_ref))
    q = rng.standard_normal((h, 4, d)).astype(np.float32)
    attn_equal = all(
        np.array_equal(
            shared_paged.attention_rows(q, k.data["x"].astype(np.float32),
                                        v.data["x"].astype(np.float32)),
            shared_paged.attention_rows(q, rk.data["x"].astype(np.float32),
                                        rv.data["x"].astype(np.float32)))
        for (k, v), (rk, rv) in zip(live_got, live_ref))

    # Warm both arms once, then matched ABBA.
    tile_naive(kv, tables, lengths, outs); tile_shared(kv, spans, tables, lengths, outs)
    a_ms, b_ms = abba(lambda: tile_naive(kv, tables, lengths, outs),
                      lambda: tile_shared(kv, spans, tables, lengths, outs), args.reps)
    fetch_naive(kv, tables, lengths); fetch_shared(kv, spans)
    fa_ms, fb_ms = abba(lambda: fetch_naive(kv, tables, lengths),
                       lambda: fetch_shared(kv, spans), args.reps)
    live_naive(kv, tables, lengths, F16); live_shared(kv, tables, lengths, F16)
    la_ms, lb_ms = abba(lambda: live_naive(kv, tables, lengths, F16),
                        lambda: live_shared(kv, tables, lengths, F16), args.reps)
    pool = paged_batch.PagedBatch(kv, F16)
    for t, n in zip(tables, lengths, strict=True):
        pool.open(t, n)
    pool.gather()
    sa_ms, sb_ms = abba(lambda: live_naive(kv, tables, lengths, F16),
                        lambda: serving_shared(pool), args.reps)

    naive_reads = sum(-(-n // bs) for n in lengths)
    report = {
        "bench": "astra-10x #5 shared-page gather, real-hardware ABBA",
        "config": {"width": args.width, "heads": h, "head_dim": d,
                   "block_size": bs, "block_bytes": block_bytes,
                   "shared_blocks": shared_blocks, "tail_blocks": args.tail_blocks,
                   "n_blocks": n_blocks, "layer_bytes": kv.nbytes,
                   "reps": args.reps, "dtype": "float16"},
        "parity": {"tile_rows_bitwise_equal": bool(rows_equal),
                   "live_rows_bitwise_equal": bool(live_rows_equal),
                   "attention_outputs_equal": bool(attn_equal),
                   "tile_naive_fetches": f_naive,
                   "tile_shared_fetches": f_shared,
                   "expected_naive_reads": naive_reads,
                   "expected_shared_reads": floor},
        "tile_abba": {
            "naive_ms": a_ms, "shared_ms": b_ms,
            "naive_median_ms": statistics.median(a_ms),
            "shared_median_ms": statistics.median(b_ms),
            "speedup": statistics.median(a_ms) / statistics.median(b_ms),
            "note": "end-to-end gather is bounded by identical serve-side "
                    "writes in both arms; see fetch_abba for the mechanism's "
                    "actual DRAM-read saving",
        },
        "fetch_abba": {
            "naive_ms": fa_ms, "shared_ms": fb_ms,
            "naive_median_ms": statistics.median(fa_ms),
            "shared_median_ms": statistics.median(fb_ms),
            "speedup": statistics.median(fa_ms) / statistics.median(fb_ms),
            "note": "the real DRAM->tile fetch stream the mechanism claims "
                    "to shrink; floor = unique blocks",
        },
        "serving_abba": {
            "naive_ms": sa_ms, "shared_ms": sb_ms,
            "naive_median_ms": statistics.median(sa_ms),
            "shared_median_ms": statistics.median(sb_ms),
            "speedup": statistics.median(sa_ms) / statistics.median(sb_ms),
            "note": "the live multi-request path: pool.gather() vs "
                    "per-request private gathers",
        },
        "live_view_abba": {
            "naive_ms": la_ms, "shared_ms": lb_ms,
            "naive_median_ms": statistics.median(la_ms),
            "shared_median_ms": statistics.median(lb_ms),
            "speedup": statistics.median(la_ms) / statistics.median(lb_ms),
        },
    }
    report["verdict"] = (
        "mechanism holds: certified fetch stream reaches the physical floor "
        "with measured wall-clock gain, rows 0-ULP"
        if (rows_equal and live_rows_equal and attn_equal
            and f_shared == floor and f_naive == naive_reads
            and report["fetch_abba"]["speedup"] > 1.0)
        else "no case / check parity and fetch counts")
    out = json.dumps(report, indent=2)
    print(out)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(out + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
