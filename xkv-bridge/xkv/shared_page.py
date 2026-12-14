"""Shared-page attention read dispatch: certified-width spans over paged KV.

Astra splice plan mechanism #5: tile the same immutable K/V into on-chip
memory once for several divergent queries, instead of scanning the same
pages once per query. This module is the lane-independent half. It imports
only the standard library so other lanes can drive it as a subprocess
(`python xkv/shared_page.py plan`), the same pattern desc.py and wshare.py
use; the numpy row-delivery half lives in xkv/engines/shared_paged.py.

Model. Every query q reads KV token positions [0, lengths[q]) from its own
block table over one paged layer; column c of a table names the physical
block holding positions [c*block_size, c*block_size+block_size). A *span* is
a maximal run of columns over which the reader partition — which sets of
queries read the same physical block — stays constant. Certified width is
derived, never declared: it counts the queries proven by the tables
themselves to read identical physical bytes in a column. A block no query
reads (the reference masks it completely) is skipped, matching the plan's
gate; a block k < width queries read forms its own narrower group rather
than being promoted.

Dispatch. `schedule(plan)` emits span-major reads: each group's blocks once
per span, served to every reader in the group. `account(reads, ...)`
simulates the fetch stream against a bounded resident set so a profile can
compare four private scans against span dispatch, and can flag the kill
case: when the resident set already satisfies the repeated reads (a cache
large enough to hold the working set), private scans hit and shared-page
reading buys nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Group:
    """Readers that share one physical block stream inside a span."""

    readers: frozenset[int]
    blocks: tuple[int, ...]  # one block id per column of the span, in order


@dataclass(frozen=True)
class Span:
    """Columns [c0, c1) over which the reader partition is constant."""

    c0: int
    c1: int
    groups: tuple[Group, ...]

    @property
    def width(self) -> int:
        """Largest certified read-sharing width in the span."""
        return max((len(g.readers) for g in self.groups), default=0)


def column_counts(block_tables: Sequence[Sequence[int]], block_size: int,
             lengths: Sequence[int]) -> int:
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if len(block_tables) != len(lengths):
        raise ValueError(f"{len(block_tables)} block tables vs {len(lengths)} lengths")
    cols = []
    for q, (table, n) in enumerate(zip(block_tables, lengths)):
        if n < 0:
            raise ValueError(f"query {q} length must be >= 0, got {n}")
        need = -(-n // block_size)
        if len(table) < need:
            raise ValueError(f"query {q}: {len(table)} blocks cannot hold {n} tokens")
        cols.append(need)
    return max(cols, default=0)


def plan_spans(block_tables: Sequence[Sequence[int]], block_size: int,
               lengths: Sequence[int]) -> list[Span]:
    """Certified shared-page spans for `width` queries over one paged layer.

    Groups, per column, the readers whose block tables name the same
    physical block; merges adjacent columns with an identical reader
    partition into one span. A query whose declared shared prefix diverges
    is not trusted back: it leaves the group at that column and reads its
    own blocks — the emitted width reflects what the tables prove.
    """
    n_cols = column_counts(block_tables, block_size, lengths)
    spans: list[Span] = []
    c0 = 0
    sig: tuple[frozenset[int], ...] = ()
    acc: dict[frozenset[int], list[int]] = {}
    for c in range(n_cols + 1):
        if c < n_cols:
            by_block: dict[int, set[int]] = {}
            for q, table in enumerate(block_tables):
                if c * block_size < lengths[q]:
                    by_block.setdefault(table[c], set()).add(q)
            new_sig = tuple(sorted(
                (frozenset(rs) for rs in by_block.values()), key=sorted))
            new_blocks = {
                frozenset(rs): blk for blk, rs in by_block.items()}
        else:
            new_sig, new_blocks = (), {}
        if c == 0:
            sig, acc = new_sig, {rs: [blk] for rs, blk in new_blocks.items()}
            continue
        if new_sig != sig:
            if sig:
                spans.append(Span(c0, c, tuple(
                    Group(rs, tuple(blocks)) for rs, blocks in acc.items())))
            c0, sig = c, new_sig
            acc = {rs: [blk] for rs, blk in new_blocks.items()}
        else:
            for rs, blk in new_blocks.items():
                acc[rs].append(blk)
    return spans


@dataclass(frozen=True)
class Read:
    """One physical block fetch, served to `readers` queries."""

    block: int
    readers: frozenset[int]


def schedule(spans: Sequence[Span]) -> list[Read]:
    """Span-major fetch order: each certified block once per span."""
    reads: list[Read] = []
    for span in spans:
        seen: set[int] = set()
        for group in span.groups:
            for block in group.blocks:
                if block not in seen:
                    seen.add(block)
                    reads.append(Read(block, group.readers))
    return reads


def private_reads(block_tables: Sequence[Sequence[int]], block_size: int,
                  lengths: Sequence[int]) -> list[Read]:
    """The baseline: each query scans its whole table alone."""
    n_cols = column_counts(block_tables, block_size, lengths)
    reads: list[Read] = []
    for q, table in enumerate(block_tables):
        for c in range(n_cols):
            if c * block_size < lengths[q]:
                reads.append(Read(table[c], frozenset({q})))
    return reads


def unique_reads(block_tables: Sequence[Sequence[int]], block_size: int,
                 lengths: Sequence[int]) -> int:
    """Physical-floor count: distinct blocks any query needs."""
    n_cols = column_counts(block_tables, block_size, lengths)
    seen: set[int] = set()
    for q, table in enumerate(block_tables):
        for c in range(n_cols):
            if c * block_size < lengths[q]:
                seen.add(table[c])
    return len(seen)


@dataclass(frozen=True)
class Account:
    """Result of running a read stream past a bounded resident set."""

    dram_reads: int
    hits: int
    bytes: int

    @property
    def fetches(self) -> int:
        return self.dram_reads + self.hits


def account(reads: Sequence[Read], block_bytes: int,
            resident_blocks: int = 0) -> Account:
    """Count DRAM fetches and hits for `reads` against an LRU resident set
    of `resident_blocks` blocks (0 = every fetch misses, the cold case)."""
    resident: list[int] = []
    dram = hits = 0
    for read in reads:
        if resident_blocks > 0 and read.block in resident:
            hits += 1
            resident.remove(read.block)
            resident.append(read.block)
            continue
        dram += 1
        if resident_blocks > 0:
            resident.append(read.block)
            if len(resident) > resident_blocks:
                resident.pop(0)
    return Account(dram, hits, dram * block_bytes)


def compare(block_tables: Sequence[Sequence[int]], block_size: int,
            lengths: Sequence[int], block_bytes: int,
            resident_blocks: int = 0) -> dict:
    """One-call profile: private scans vs certified shared-page dispatch."""
    spans = plan_spans(block_tables, block_size, lengths)
    shared = account(schedule(spans), block_bytes, resident_blocks)
    private = account(private_reads(block_tables, block_size, lengths),
                      block_bytes, resident_blocks)
    floor = unique_reads(block_tables, block_size, lengths)
    return {
        "private": {"dram_reads": private.dram_reads, "hits": private.hits,
                    "bytes": private.bytes},
        "shared": {"dram_reads": shared.dram_reads, "hits": shared.hits,
                   "bytes": shared.bytes},
        "floor_blocks": floor,
        "floor_bytes": floor * block_bytes,
        "read_ratio": private.dram_reads / shared.dram_reads
        if shared.dram_reads else None,
        "spans": [{"c0": s.c0, "c1": s.c1, "width": s.width,
                   "groups": [{"readers": sorted(g.readers),
                               "blocks": len(g.blocks)}
                              for g in s.groups]}
                  for s in spans],
    }


def _json_arg(value: str):
    try:
        return json.loads(value)
    except json.JSONDecodeError as ex:
        raise argparse.ArgumentTypeError(str(ex)) from ex


def _main(argv) -> int:
    """Argv/JSON surface for callers outside the xkv-bridge lane."""
    ap = argparse.ArgumentParser(prog="shared_page")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="certified spans + read accounting for one layer")
    p.add_argument("job", type=_json_arg,
                   help='{"block_tables": [[int]], "block_size": int, '
                        '"lengths": [int], "block_bytes": int, '
                        '"resident_blocks": int?}')
    args = ap.parse_args(argv)
    try:
        if args.cmd == "plan":
            job = args.job
            out = compare(job["block_tables"], job["block_size"],
                          job["lengths"], job["block_bytes"],
                          job.get("resident_blocks", 0))
            print(json.dumps(out))
            return 0
    except (KeyError, TypeError, ValueError) as ex:
        print(f"shared_page {args.cmd}: {ex}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
