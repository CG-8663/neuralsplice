"""I/O-cost-aware speculative tree pruning and draft-driven async expert prefetch.

Two upgrades for partial-residency MoE on unified-memory Macs, specified by
Joshua directive #15144 and inspired by Workbook #164. Clean-room: every rule
here comes from the directive text, not from any external tree.

1. Pruning — each candidate branch of the draft tree (a DFlash2 or MTP
   proposal) is priced by ``acceptance * depth - marginal_io_cost`` and
   dropped when that value falls below ``min_value``. The marginal cost
   prices only the cold experts this branch newly needs: bytes per expert
   over the measured device read bandwidth, plus a per-fetch latency term.
   Branches are priced in acceptance order so experts fetched for one
   branch are free to the next — that is what makes the cost marginal.
   Ancestors of surviving branches always survive with them.

   The target's sampling path is never touched. Pruning only decides which
   draft branches get verified this step; speculative decoding's guarantee
   does the rest (the accepted-token distribution equals the target's own,
   whatever the draft proposes), and ``tests/test_spec_io_parity.py``
   proves it on a deterministic simulator.

2. Prefetch — the surviving branches name the experts they touch. Every
   non-resident expert is queued for async fetch in branch-score order,
   deduplicated, capped at ``max_in_flight``. ``plan_prefetch`` is pure:
   it returns the queue, the caller executes it off the audio/decode path.

Pure and deterministic: no clocks, no sleeps, no I/O — the caller supplies
residency, bandwidth and measurements, exactly like the rest of this
package.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

ExpertKey = tuple[int, int]  # (layer, expert_id)


@dataclass(frozen=True)
class Branch:
    """One candidate branch of the draft tree, priced before verification."""

    branch_id: int
    parent_id: int | None  # None for the trunk
    acceptance: float  # P(this branch is accepted), from the drafter's own confidence
    depth: int  # tokens this branch would save if accepted
    experts: tuple[ExpertKey, ...]  # MoE experts this branch routes through

    def __post_init__(self) -> None:
        if not 0.0 <= self.acceptance <= 1.0:
            raise ValueError("acceptance is a probability in [0, 1]")
        if self.depth < 0:
            raise ValueError("depth counts tokens, so it is never negative")


@dataclass(frozen=True)
class IoModel:
    """Device fetch pricing: bytes per cold expert, read bandwidth, per-fetch latency."""

    bytes_per_expert: int
    read_bandwidth_bps: float  # measured SSD/NVMe read bandwidth, bytes/second
    fetch_latency_s: float = 0.0  # per-fetch fixed cost (queue + seek + completion)

    def __post_init__(self) -> None:
        if self.bytes_per_expert <= 0 or self.read_bandwidth_bps <= 0 or self.fetch_latency_s < 0:
            raise ValueError("bytes and bandwidth are positive, latency is non-negative")

    def cost(self, cold_experts: int) -> float:
        """Seconds to fetch ``cold_experts`` experts from cold storage."""
        if cold_experts <= 0:
            return 0.0
        return cold_experts * (self.bytes_per_expert / self.read_bandwidth_bps + self.fetch_latency_s)


def marginal_cold_experts(
    branches: Sequence[Branch],
    resident: Callable[[ExpertKey], bool] | Mapping[ExpertKey, bool] | Iterable[ExpertKey],
) -> dict[int, frozenset[ExpertKey]]:
    """The cold experts each branch NEWLY needs, priced in acceptance order.

    Branches are walked best-first; an expert a higher-accepted branch already
    pays for is free to every later branch. A resident expert is free to all.
    """
    lookup = _lookup(resident)
    fetched: set[ExpertKey] = set()
    marginal: dict[int, frozenset[ExpertKey]] = {}
    for branch in sorted(branches, key=lambda b: b.acceptance, reverse=True):
        cold = {e for e in branch.experts if not lookup(e)}
        marginal[branch.branch_id] = frozenset(cold - fetched)
        fetched |= cold
    return marginal


def prune(
    branches: Sequence[Branch],
    resident: Callable[[ExpertKey], bool] | Mapping[ExpertKey, bool] | Iterable[ExpertKey],
    io: IoModel,
    min_value: float = 0.0,
) -> tuple[Branch, ...]:
    """Drop branches whose expected value falls below ``min_value``.

    Value is ``acceptance * depth - marginal_io_cost`` in seconds-of-I/O units.
    Ancestors of every survivor survive too; the returned branches keep the
    input's order. The target's sampling path is not an input to this
    function — pruning cannot move the accepted-token distribution.
    """
    marginal = marginal_cold_experts(branches, resident)
    by_id = {b.branch_id: b for b in branches}
    kept_ids: set[int] = set()
    for branch in branches:
        value = branch.acceptance * branch.depth - io.cost(len(marginal[branch.branch_id]))
        if value >= min_value:
            kept_ids.add(branch.branch_id)
            parent = branch.parent_id
            while parent is not None and parent not in kept_ids:
                kept_ids.add(parent)
                parent = by_id[parent].parent_id if parent in by_id else None
    return tuple(b for b in branches if b.branch_id in kept_ids)


def plan_prefetch(
    branches: Sequence[Branch],
    resident: Callable[[ExpertKey], bool] | Mapping[ExpertKey, bool] | Iterable[ExpertKey],
    max_in_flight: int,
) -> tuple[ExpertKey, ...]:
    """Cold experts to prefetch, best-branch first, deduplicated, capped.

    The caller executes the queue off the decode path; this function is pure.
    """
    if max_in_flight <= 0:
        return ()
    lookup = _lookup(resident)
    queued: list[ExpertKey] = []
    seen: set[ExpertKey] = set()
    for branch in sorted(branches, key=lambda b: b.acceptance, reverse=True):
        for expert in branch.experts:
            if lookup(expert) or expert in seen:
                continue
            seen.add(expert)
            queued.append(expert)
            if len(queued) >= max_in_flight:
                return tuple(queued)
    return tuple(queued)


def _lookup(
    resident: Callable[[ExpertKey], bool] | Mapping[ExpertKey, bool] | Iterable[ExpertKey],
) -> Callable[[ExpertKey], bool]:
    """Residency as a predicate, a mapping or a plain membership set — tests use all three."""
    if callable(resident):
        return resident
    if isinstance(resident, Mapping):
        return lambda expert: bool(resident.get(expert, False))
    members = frozenset(resident)  # type: ignore[arg-type]
    return lambda expert: expert in members


__all__ = ["Branch", "ExpertKey", "IoModel", "marginal_cold_experts", "plan_prefetch", "prune"]
