"""KVQSA: query-selected-attention routing summaries and hybrid SWA/global
layer masks for xkv state transfer (#15780).

A cross-box KV handoff or a host-RAM park of a 512K-1M-token context
should not have to move the full dense KV. A hybrid sliding-window/global
model needs only two things to resume elsewhere:

* the sliding-window tail pages (what every SWA layer stores anyway), and
* the top-K global pages the query selects (QSA) for the global layers.

This module is the canonical home for that vocabulary:

* ``LayerMask`` / ``mask_from_config`` — the hybrid SWA/global layer mask
  from ordinary model-config fields (``layer_types``,
  ``sliding_window_pattern``, ``sliding_window``). Ambiguous configs are
  refused by name, never guessed.
* ``QsaSummary`` + ``encode_summary``/``decode_summary`` — the compact
  routing summary: one bit per page over the whole context. 1M tokens at
  16 tokens/page is a 8 KiB summary instead of an index list, and the
  encoding is deterministic byte-for-byte.
* ``transfer_plan`` — the page set each layer class actually transfers,
  with exact accounting against the dense baseline.

Like ``desc.py`` this module is stdlib-only so other lanes can run it as
a subprocess: the lane boundary (tools/boundaries.py) forbids importing
``xkv`` from outside xkv-bridge, so the canonical surfaces are the module
API here and the ``kvqsa.py mask|plan`` CLI at the bottom.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

SCHEMA = "kvqsa-bitset/1"
_MAGIC = b"KQS1"
_HEAD = struct.Struct("<4sIII")  # magic, page_tokens, n_pages, top_k

_FULL_LAYER_MARKERS = ("full_attention", "global", "full", "global_attention")
_SWA_LAYER_MARKERS = ("sliding_attention", "swa", "sliding", "local")


@dataclass(frozen=True)
class LayerMask:
    """Which model layers attend globally vs through a sliding window.

    ``swa_window_tokens == 0`` means every layer is global (dense). A
    positive window with an empty ``global_layers`` means every layer is
    sliding-window — still a valid mask, and the transfer plan is tail
    pages only.
    """

    n_layer: int
    swa_window_tokens: int
    global_layers: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.n_layer <= 0:
            raise ValueError(f"n_layer must be positive, got {self.n_layer}")
        if self.swa_window_tokens < 0:
            raise ValueError(
                f"swa_window_tokens must be >= 0, got {self.swa_window_tokens}")
        bad = [i for i in self.global_layers
               if not 0 <= i < self.n_layer]
        if bad:
            raise ValueError(
                f"global layer indices out of range: {bad} (n_layer={self.n_layer})")

    @property
    def swa_layers(self) -> tuple[int, ...]:
        if self.swa_window_tokens == 0:
            return ()
        g = set(self.global_layers)
        return tuple(i for i in range(self.n_layer) if i not in g)

    @property
    def is_hybrid(self) -> bool:
        return self.swa_window_tokens > 0 and bool(self.swa_layers)

    def as_dict(self) -> dict:
        return {
            "n_layer": self.n_layer,
            "swa_window_tokens": self.swa_window_tokens,
            "global_layers": list(self.global_layers),
            "swa_layers": list(self.swa_layers),
            "is_hybrid": self.is_hybrid,
        }


def _config_int(config: Mapping, *names: str) -> int | None:
    for name in names:
        value = config.get(name)
        if isinstance(value, bool):
            continue
        if isinstance(value, int) and value > 0:
            return value
        if isinstance(value, float) and value > 0 and value.is_integer():
            return int(value)
    return None


def _global_from_pattern(n_layer: int, pattern: int) -> tuple[int, ...]:
    """Every P-th layer is global; the rest are sliding-window. Counted
    1-based like the config vocab: layer i is global iff (i+1) % P == 0."""
    return tuple(i for i in range(n_layer) if (i + 1) % pattern == 0)


def _global_from_layer_types(n_layer: int, types: Sequence) -> tuple[int, ...]:
    if len(types) < n_layer:
        raise ValueError(
            f"layer_types lists {len(types)} entries for {n_layer} layers")
    out = []
    for i in range(n_layer):
        kind = str(types[i]).lower()
        if kind in _FULL_LAYER_MARKERS:
            out.append(i)
        elif kind not in _SWA_LAYER_MARKERS:
            raise ValueError(f"layer_types[{i}] is not a known kind: {types[i]!r}")
    return tuple(out)


def mask_from_config(config: Mapping) -> LayerMask:
    """Build the hybrid mask from a model config dict.

    Accepted vocab: ``n_layer``/``block_count``/``num_hidden_layers`` for
    the layer count, ``layer_types`` for an explicit per-layer list,
    ``sliding_window_pattern`` for "every P-th layer global", and
    ``sliding_window`` for the window size in tokens. When several
    declensions coexist they must agree — a config that names both
    ``layer_types`` and a pattern that disagrees is refused, not resolved.
    """
    n_layer = _config_int(config, "n_layer", "block_count",
                          "num_hidden_layers")
    if n_layer is None:
        raise ValueError("config declares no usable layer count "
                         "(n_layer / block_count / num_hidden_layers)")
    window = _config_int(config, "sliding_window") or 0
    pattern = _config_int(config, "sliding_window_pattern")
    types = config.get("layer_types")

    declared: list[tuple[int, ...]] = []
    if types is not None:
        if not isinstance(types, Sequence) or isinstance(types, (str, bytes)):
            raise ValueError("layer_types must be a list of layer kinds")
        declared.append(_global_from_layer_types(n_layer, list(types)))
    if pattern is not None:
        if pattern < 2:
            raise ValueError(
                f"sliding_window_pattern must be >= 2, got {pattern}")
        declared.append(_global_from_pattern(n_layer, pattern))
    if len(declared) > 1 and len({d for d in declared}) > 1:
        raise ValueError("config disagrees on global layers: layer_types "
                         "and sliding_window_pattern name different sets")
    if declared:
        global_layers = declared[0]
    elif window > 0:
        global_layers = ()
    else:
        global_layers = tuple(range(n_layer))
    return LayerMask(n_layer=n_layer, swa_window_tokens=window,
                     global_layers=global_layers)


@dataclass(frozen=True)
class QsaSummary:
    """Compact routing summary: the top-K global pages a query selected.

    ``selected`` is a sorted set of page indices over the whole context;
    ``top_k`` is the selection budget (selected may be smaller when a
    score floor pruned candidates). The wire form is a bitset — one bit
    per page — so size scales with context length, not selection size.
    """

    page_tokens: int
    n_pages: int
    top_k: int
    selected: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.page_tokens <= 0 or self.n_pages <= 0:
            raise ValueError("page_tokens and n_pages must be positive")
        bad = [p for p in self.selected if not 0 <= p < self.n_pages]
        if bad:
            raise ValueError(f"selected pages out of range: {bad}")
        if tuple(sorted(set(self.selected))) != tuple(self.selected):
            raise ValueError("selected must be sorted and unique")
        if len(self.selected) > self.top_k:
            raise ValueError(
                f"{len(self.selected)} selected pages exceed top_k={self.top_k}")

    def as_dict(self) -> dict:
        return {
            "schema": SCHEMA,
            "page_tokens": self.page_tokens,
            "n_pages": self.n_pages,
            "top_k": self.top_k,
            "selected": list(self.selected),
        }


def select_top_k(scores: Sequence[float], k: int, *,
                 min_score: float | None = None) -> tuple[int, ...]:
    """Deterministic top-K page selection: sort by score descending, ties
    break on the lower page index so equal scores select leftmost pages.
    ``min_score`` prunes below-threshold candidates even inside budget."""
    if k <= 0:
        raise ValueError(f"top_k must be positive, got {k}")
    ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    if min_score is not None:
        ranked = [i for i in ranked if scores[i] >= min_score]
    return tuple(sorted(ranked[:k]))


def summarize_scores(scores: Sequence[float], page_tokens: int, top_k: int,
                     *, min_score: float | None = None) -> QsaSummary:
    """QSA scores over pages -> the compact routing summary."""
    if not scores:
        raise ValueError("no page scores to summarize")
    return QsaSummary(page_tokens=page_tokens, n_pages=len(scores),
                      top_k=top_k,
                      selected=select_top_k(scores, top_k,
                                            min_score=min_score))


def encode_summary(summary: QsaSummary) -> bytes:
    """Canonical wire form: magic + header + one bit per page, MSB-first
    per byte, tail bits zeroed. Byte-deterministic for a given summary."""
    n_bytes = (summary.n_pages + 7) // 8
    bits = bytearray(n_bytes)
    for page in summary.selected:
        bits[page // 8] |= 0x80 >> (page % 8)
    return _HEAD.pack(_MAGIC, summary.page_tokens, summary.n_pages,
                      summary.top_k) + bytes(bits)


def decode_summary(data: bytes) -> QsaSummary:
    """Inverse of encode_summary; malformed frames raise ValueError."""
    if len(data) < _HEAD.size:
        raise ValueError("summary too short for header")
    magic, page_tokens, n_pages, top_k = _HEAD.unpack_from(data)
    if magic != _MAGIC:
        raise ValueError(f"bad summary magic {magic!r}")
    n_bytes = (n_pages + 7) // 8
    payload = data[_HEAD.size:]
    if len(payload) != n_bytes:
        raise ValueError(
            f"summary carries {len(payload)} bitset bytes, expected {n_bytes}")
    selected = []
    for page in range(n_pages):
        if payload[page // 8] & (0x80 >> (page % 8)):
            selected.append(page)
    if n_pages % 8 and payload[-1] & (0xFF >> (n_pages % 8)):
        raise ValueError("non-canonical summary: tail bits set beyond n_pages")
    return QsaSummary(page_tokens=page_tokens, n_pages=n_pages,
                      top_k=top_k, selected=tuple(selected))


def tail_pages(n_tokens: int, page_tokens: int,
               window_tokens: int) -> tuple[int, ...]:
    """Page indices covering the last ``window_tokens`` tokens — what a
    sliding-window layer must receive to resume."""
    if n_tokens <= 0 or page_tokens <= 0:
        raise ValueError("n_tokens and page_tokens must be positive")
    if window_tokens <= 0:
        return ()
    start = max(0, n_tokens - window_tokens)
    return tuple(range(start // page_tokens,
                       (n_tokens + page_tokens - 1) // page_tokens))


def transfer_plan(mask: LayerMask, summary: QsaSummary,
                  n_tokens: int | None = None) -> dict:
    """The page set each layer class transfers, plus dense-baseline
    accounting. Global layers receive the QSA-selected pages unioned with
    the tail (the tail is also where SWA layers live — overlapping global
    reads still need it); SWA layers receive only the tail. A dense mask
    (window 0) has no tail term: global layers take just the selection."""
    n_tokens = (summary.n_pages * summary.page_tokens
                if n_tokens is None else n_tokens)
    tail = tail_pages(n_tokens, summary.page_tokens,
                      mask.swa_window_tokens)
    global_pages = tuple(sorted(set(summary.selected) | set(tail)))
    swa = mask.swa_layers
    glob = mask.global_layers if mask.swa_window_tokens > 0 else tuple(
        range(mask.n_layer))
    pages_out = len(glob) * len(global_pages) + len(swa) * len(tail)
    pages_dense = mask.n_layer * summary.n_pages
    return {
        "schema": SCHEMA,
        "layers": {"global": list(glob), "swa": list(swa)},
        "pages": {"global": list(global_pages), "swa_tail": list(tail)},
        "counts": {
            "pages_transferred": pages_out,
            "pages_dense": pages_dense,
            "transfer_fraction": (round(pages_out / pages_dense, 6)
                                  if pages_dense else None),
            "selected_pages": len(summary.selected),
            "tail_pages": len(tail),
        },
        "n_tokens": n_tokens,
        "swa_window_tokens": mask.swa_window_tokens,
    }


def main(argv: list[str] | None = None) -> int:
    """Cross-lane CLI: `kvqsa.py mask CONFIG_JSON` prints the layer mask;
    `kvqsa.py plan MASK_JSON SUMMARY_JSON` prints the transfer plan."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mask", help="model config JSON -> layer mask")
    m.add_argument("config", help="config JSON object or @path")
    p = sub.add_parser("plan", help="mask JSON + summary JSON -> transfer plan")
    p.add_argument("mask")
    p.add_argument("summary")
    args = ap.parse_args(argv)

    def load(raw: str):
        return json.loads(open(raw[1:]).read() if raw.startswith("@") else raw)

    try:
        if args.cmd == "mask":
            print(json.dumps(mask_from_config(load(args.config)).as_dict()))
            return 0
        mask_d = load(args.mask)
        summ_d = load(args.summary)
        mask = LayerMask(n_layer=int(mask_d["n_layer"]),
                         swa_window_tokens=int(mask_d["swa_window_tokens"]),
                         global_layers=tuple(mask_d["global_layers"]))
        summary = QsaSummary(page_tokens=int(summ_d["page_tokens"]),
                             n_pages=int(summ_d["n_pages"]),
                             top_k=int(summ_d["top_k"]),
                             selected=tuple(summ_d["selected"]))
        print(json.dumps(transfer_plan(mask, summary)))
        return 0
    except (ValueError, KeyError, TypeError, OSError, json.JSONDecodeError) as e:
        print(f"kvqsa: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
