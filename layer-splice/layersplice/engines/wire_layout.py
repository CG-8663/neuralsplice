"""Canonical hidden-state wire layout for ls_worker_gpu peers.

The declared record shape is [P,S,D] where P is the plane count. Every
backend MUST decode all three layouts; consumers fold to the materialized
single-plane carrier:

  [1,S,D]  materialized hidden (vllm/emmy emit this)
  [2,S,D]  sglang residual-stream pair: plane0=value, plane1=carried
           residual; materialized = p0 + p1 (the pending update is
           guaranteed plain-add, so folding is exact)
  [3,S,D]  sglang written-residual: plane0 IS the materialized stream;
           planes 1-2 are zero padding; materialized = p0

Producers may emit whichever layout is natural for their engine; consumers
fold. sglang additionally keeps the planes (decode side) to reconstruct its
native stream state — that is a superset of this contract.
"""

from __future__ import annotations


def fold_hidden_planes(h, n_planes: int):
    """Fold a [P,S,D] record to materialized [1,S,D] form.

    Works on anything supporting integer slicing and + (torch tensors,
    numpy arrays, nested lists handled by callers that convert first).
    n_planes comes from the declared wire shape (shape[0]), not from
    h.shape, so a producer that already folded is handled identically.
    """
    if n_planes == 1:
        return h
    if n_planes == 2:
        return h[0:1] + h[1:2]
    if n_planes == 3:
        return h[0:1]
    raise ValueError(
        f"hidden record has {n_planes} planes; canonical wire layout is "
        "[1,S,D] materialized, [2,S,D] value+residual, or [3,S,D] written "
        "residual — anything else is not a valid hidden-state record")
