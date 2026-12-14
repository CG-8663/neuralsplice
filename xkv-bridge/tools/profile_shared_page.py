#!/usr/bin/env python3
"""Profile shared-page attention reads vs private scans (astra mechanism #5).

Three traffic arms plus the physical floor, per token size:

  private_cold     width sequential private scans, nothing resident
  private_llc      the same stream past a resident set of --llc-mb; when it
                   already satisfies the repeats, cache hits kill the case
  shared           certified-width span dispatch (xkv.shared_page)
  floor            distinct physical blocks — what the best native
                   shared-page path (a prefix-aware batch kernel) reads

A small real paged layer additionally runs the bitwise gate: shared_gather
rows must equal vllm_paged.gather rows element-for-element.

  python3 tools/profile_shared_page.py --json receipts/x.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from xkv import shared_page
from xkv.engines import shared_paged, vllm_paged
from xkv.tensor import F16


def synth_tables(width: int, shared_blocks: int, tail_blocks: int):
    """width queries: identical shared prefix, disjoint private tails."""
    tables, lengths = [], []
    nxt = shared_blocks
    for _ in range(width):
        tail = list(range(nxt, nxt + tail_blocks))
        tables.append(list(range(shared_blocks)) + tail)
        lengths.append((shared_blocks + tail_blocks) * 16)
        nxt += tail_blocks
    return tables, lengths


def arm(tables, lengths, block_size, block_bytes, resident_blocks):
    spans = shared_page.plan_spans(tables, block_size, lengths)
    return {
        "private_cold": shared_page.account(
            shared_page.private_reads(tables, block_size, lengths),
            block_bytes, 0),
        "private_llc": shared_page.account(
            shared_page.private_reads(tables, block_size, lengths),
            block_bytes, resident_blocks),
        "shared": shared_page.account(
            shared_page.schedule(spans), block_bytes, 0),
        "floor_blocks": shared_page.unique_reads(tables, block_size, lengths),
    }


def gate_check(seed: int = 0):
    """Bitwise gates on a real paged layer: row equivalence of delivered K/V
    plus the fused kernel's width-4 vs width-1 output parity."""
    rng = np.random.default_rng(seed)
    h, d, bs, nb = 8, 128, 16, 400
    kv = rng.standard_normal((nb, h, bs, 2 * d)).astype(np.float16)
    tables, _ = synth_tables(4, 128, 16)
    lengths = [(128 + 16) * bs] * 4
    spans = shared_page.plan_spans(tables, bs, lengths)
    got = shared_paged.shared_gather(kv, spans, tables, lengths, F16)
    equal = rows = 0
    for q, (k, v) in enumerate(got):
        rk, rv = vllm_paged.gather(kv, tables[q], lengths[q], F16)
        rows += k.data["x"].shape[1] * 2
        equal += int(np.array_equal(k.data["x"], rk.data["x"]))
        equal += int(np.array_equal(v.data["x"], rv.data["x"]))
    # fused kernel: width-4 output must equal each query's own width-1 run
    queries = rng.standard_normal((4, h, 2, d)).astype(np.float32)
    reader = shared_paged.SharedReader(kv)
    fused = shared_paged.fused_attention(kv, spans, tables, lengths,
                                         queries, F16, reader=reader)
    fused_equal = 0
    for q in range(4):
        serial = shared_paged.fused_attention(
            kv, shared_page.plan_spans([tables[q]], bs, [lengths[q]]),
            [tables[q]], [lengths[q]], queries[q:q + 1], F16)
        fused_equal += int(np.array_equal(fused[q], serial[0]))
    return {"tensor_pairs_equal": equal, "expected": 2 * len(got),
            "kv_rows_compared": rows,
            "fused_width4_vs_width1_equal": fused_equal,
            "fused_expected": 4,
            "shared_block_fetches": sum(reader.fetches[b] for b in range(128)),
            "shared_blocks": 128}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Profile shared-page attention reads vs private scans")
    ap.add_argument("--tokens", type=int, nargs="+", default=[16384, 65536])
    ap.add_argument("--width", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--tail", type=int, default=256)
    ap.add_argument("--llc-mb", type=float, default=64.0,
                    help="resident-set size for the private_llc arm")
    ap.add_argument("--elem-bytes", type=int, default=2)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    block_bytes = args.heads * args.block_size * 2 * args.dim * args.elem_bytes
    llc_blocks = int(args.llc_mb * 2**20 / block_bytes)
    report = {
        "mechanism": "astra-10x #5 shared attention pages",
        "config": {"width": args.width, "heads": args.heads,
                   "head_dim": args.dim, "block_size": args.block_size,
                   "elem_bytes": args.elem_bytes,
                   "block_bytes": block_bytes,
                   "tail_tokens": args.tail, "llc_mb": args.llc_mb,
                   "llc_blocks": llc_blocks},
        "gate": gate_check(),
        "sizes": {},
    }
    for tokens in args.tokens:
        shared_blocks = tokens // args.block_size
        tail_blocks = args.tail // args.block_size
        tables, lengths = synth_tables(args.width, shared_blocks, tail_blocks)
        t0 = time.perf_counter()
        arms = arm(tables, lengths, args.block_size, block_bytes, llc_blocks)
        sim_ms = (time.perf_counter() - t0) * 1e3
        pv, sv = arms["private_cold"], arms["shared"]
        resident = arms["private_llc"]
        floor_b = arms["floor_blocks"]
        case = (sv.dram_reads == floor_b
                and pv.dram_reads > sv.dram_reads
                and resident.dram_reads > sv.dram_reads)
        report["sizes"][str(tokens)] = {
            "shared_blocks": shared_blocks, "tail_blocks": tail_blocks,
            "private_cold": pv.__dict__, "private_llc": resident.__dict__,
            "shared": sv.__dict__, "floor_blocks": floor_b,
            "private_to_shared_read_ratio":
                pv.dram_reads / sv.dram_reads,
            "shared_vs_floor": sv.dram_reads - floor_b,
            "llc_already_satisfies": resident.dram_reads <= sv.dram_reads,
            "sim_ms": sim_ms,
            "verdict": ("case holds: dispatch reaches the floor, private "
                        "scans pay the full width")
                if case else
                ("no case: resident set already satisfies the reads"
                 if resident.dram_reads <= sv.dram_reads
                 else "dispatch above the floor or private already cheap"),
        }
    out = json.dumps(report, indent=2)
    print(out)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(out + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
