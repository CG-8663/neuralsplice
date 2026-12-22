"""Frozen-trunk rank-64 KVBridge: read-only deep-layer KV for a drafter.

On a looped or elastic-depth trunk the layers a drafter most wants —
the deep ones, computed last — are the same physical layers the trunk
re-runs every pass. A draft head that writes its own KV there would
land it in a cache the trunk still owns: the next pass reads the draft
write as trunk state and every later pass is poisoned. The bridge is
the safe path: the drafter reads a physical layer's K and V through a
rank-64 low-rank projection into its own head space and never writes.

The contract, stated so a caller can rely on it:

* **Frozen trunk.** Trunk K/V are inputs only. ``read`` returns new
  arrays the drafter owns; the trunk buffers are never aliased for
  mutation and ``write``/``append`` refuse unconditionally.
* **Rank-64.** The projection is a factor pair ``P [src_dim, rank]``,
  ``Q [rank, dst_dim]`` (spec rank 64) applied per head on the last
  axis: ``K' = K @ (P @ Q)``. A rank above ``min(src_dim, dst_dim)``
  is refused — it buys nothing and hides a config error.
* **Expanded → physical.** A looped trunk re-runs physical layers
  [loop_start, loop_end) for loop_count passes: pass p of physical
  layer j lands at expanded index j + p*B (B = loop_end - loop_start).
  Reads resolve the physical layer — the passes share one physical KV
  slot set, so indexing the expanded layer directly aliases pass-0
  slots. An elastic-depth model (loop_count <= 1) maps identically.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SPEC_RANK = 64


class FrozenTrunkError(RuntimeError):
    """A caller tried to write the frozen trunk's deep KV cache."""


@dataclass(frozen=True)
class LoopGeometry:
    """A trunk's looped block in expanded-layer terms; all-zero means no loop."""

    n_layers: int            # expanded logical layer count
    loop_start: int = 0
    loop_end: int = 0
    loop_count: int = 0

    def __post_init__(self) -> None:
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be > 0, got {self.n_layers!r}")
        for name in ("loop_start", "loop_end", "loop_count"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)!r}")
        if self.loop_end and self.loop_start >= self.loop_end:
            raise ValueError("loop geometry needs loop_start < loop_end, "
                             f"got {self.loop_start!r} >= {self.loop_end!r}")

    @property
    def is_looped(self) -> bool:
        return self.loop_count > 1 and self.loop_end > self.loop_start

    def physical_layer(self, expanded: int) -> int:
        """The trunk layer that computed expanded layer `expanded`'s KV."""
        if not 0 <= expanded < self.n_layers:
            raise ValueError(f"expanded layer {expanded} outside [0, {self.n_layers})")
        if not self.is_looped or expanded < self.loop_start:
            return expanded
        block = self.loop_end - self.loop_start
        hi = self.loop_end + (self.loop_count - 1) * block
        if expanded >= hi:
            return expanded - (self.loop_count - 1) * block
        return self.loop_start + (expanded - self.loop_start) % block


@dataclass(frozen=True)
class RankProjector:
    """W = P @ Q, a rank-bounded projection between head-dim spaces."""

    p: np.ndarray          # [src_dim, rank]
    q: np.ndarray          # [rank, dst_dim]

    def __post_init__(self) -> None:
        p, q = np.asarray(self.p), np.asarray(self.q)
        if p.ndim != 2 or q.ndim != 2:
            raise ValueError(f"projector factors must be 2-D, got {p.shape!r} and {q.shape!r}")
        if p.shape[1] != q.shape[0]:
            raise ValueError(f"factor ranks disagree: {p.shape[1]} vs {q.shape[0]}")
        if not 0 < p.shape[1] <= min(p.shape[0], q.shape[1]):
            raise ValueError(f"rank {p.shape[1]} above min(src_dim {p.shape[0]}, "
                             f"dst_dim {q.shape[1]}) is refused")
        if not np.isfinite(p).all() or not np.isfinite(q).all():
            raise ValueError("projector factors must be finite")

    @property
    def rank(self) -> int:
        return int(self.p.shape[1])

    @property
    def src_dim(self) -> int:
        return int(self.p.shape[0])

    @property
    def dst_dim(self) -> int:
        return int(self.q.shape[1])

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Project [.., src_dim] into [.., dst_dim]; the input is not touched."""
        x = np.asarray(x)
        if x.shape[-1] != self.src_dim:
            raise ValueError(f"expected last dim {self.src_dim}, got {x.shape[-1]}")
        return x @ (self.p @ self.q)


class FrozenTrunkKVBridge:
    """Read-only deep-KV view of a frozen trunk for one drafter.

    `k_proj` / `v_proj` carry the rank-64 adapters for the K and V head
    spaces; a side whose spaces already agree may pass None for the
    identity. `trunk_head_dim` / `trunk_head_dim_v` are the trunk's
    per-head K/V widths — the projector src dims must equal them so a
    mismatched checkpoint is refused at construction, not mid-decode.
    """

    def __init__(self, geometry: LoopGeometry,
                 k_proj: RankProjector | None = None,
                 v_proj: RankProjector | None = None,
                 trunk_head_dim: int = 0,
                 trunk_head_dim_v: int = 0) -> None:
        self.geometry = geometry
        self.k_proj = k_proj
        self.v_proj = v_proj
        if k_proj is not None and trunk_head_dim != k_proj.src_dim:
            raise ValueError(f"K projector src_dim {k_proj.src_dim} != trunk "
                             f"head_dim {trunk_head_dim}")
        if v_proj is not None and trunk_head_dim_v != v_proj.src_dim:
            raise ValueError(f"V projector src_dim {v_proj.src_dim} != trunk "
                             f"head_dim_v {trunk_head_dim_v}")

    def physical_layer(self, expanded: int) -> int:
        return self.geometry.physical_layer(expanded)

    def read(self, expanded: int, trunk_k: np.ndarray,
             trunk_v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project one physical layer's trunk K/V into the drafter's space.

        `expanded` names the expanded layer; the trunk arrays belong to its
        physical layer (the caller resolves `physical_layer(expanded)` on
        its cache). Returns new arrays — the trunk inputs are never
        modified and never aliased, so a later trunk pass cannot observe
        anything the drafter did with them. A side with no projector still
        returns a copy: handing out the trunk buffer itself would alias it
        for mutation.
        """
        self.geometry.physical_layer(expanded)   # validates the range once
        k = np.asarray(trunk_k)
        v = np.asarray(trunk_v)
        return (k.copy() if self.k_proj is None else self.k_proj.apply(k),
                v.copy() if self.v_proj is None else self.v_proj.apply(v))

    def write(self, *_args: object, **_kwargs: object) -> None:
        raise FrozenTrunkError("the trunk's deep KV is frozen: a drafter "
                               "write into a shared loop layer poisons "
                               "every later pass")

    append = write
