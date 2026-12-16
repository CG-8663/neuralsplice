"""Opt-in Dual-Delta eviction and sparse continuation (arXiv:2612.22802).

The engine supplies learned, causally centered group projections and a trained
stage scorer. The controller never scans KV. A session's canonical tokens and
resident page table are separate from the fixed-size recurrent state.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import exp, floor, isfinite

import numpy as np

GROUP = 8
INTERVAL = 512
RECENT = 32
PROMPT_CAP = 8192


@dataclass(frozen=True, slots=True)
class Group:
    address: np.ndarray
    value: np.ndarray
    removed_value: np.ndarray
    summary: np.ndarray
    decay: float
    write_gate: float
    eviction_gate: float


class DualDelta:
    """The paper's S and D matrices, with a bounded ring of recent summaries."""

    def __init__(self, address_width: int, value_width: int, removed_width: int, summary_width: int):
        self.observation = np.zeros((value_width, address_width), dtype=np.float32)
        self.removals = np.zeros((removed_width, address_width), dtype=np.float32)
        self.summaries = np.zeros((64, summary_width), dtype=np.float32)
        self._next_summary = 0
        self._summary_count = 0

    def validate(self, group: Group) -> None:
        widths = (self.observation.shape[1], self.observation.shape[0],
                  self.removals.shape[0], self.summaries.shape[1])
        vectors = (group.address, group.value, group.removed_value, group.summary)
        if any(v.shape != (width,) or not np.isfinite(v).all() for v, width in zip(vectors, widths, strict=True)):
            raise ValueError("invalid group projection")
        if not np.isclose(group.address @ group.address, 1, atol=1e-5):
            raise ValueError("group address must have unit norm")
        if not all(0 <= gate <= 1 for gate in (group.decay, group.write_gate, group.eviction_gate)):
            raise ValueError("invalid group gate")

    def observe(self, group: Group) -> None:
        self.observation *= group.decay
        residual = group.value - self.observation @ group.address
        self.observation += np.outer(group.write_gate * residual, group.address)
        self.summaries[self._next_summary] = group.summary
        self._next_summary = (self._next_summary + 1) % len(self.summaries)
        self._summary_count = min(self._summary_count + 1, len(self.summaries))

    def recent_summaries(self) -> np.ndarray:
        if self._summary_count < len(self.summaries):
            return self.summaries[:self._summary_count]
        if self._next_summary == 0:
            return self.summaries
        return np.concatenate((self.summaries[self._next_summary:], self.summaries[:self._next_summary]))

    def commit(self, removed: Sequence[Group]) -> None:
        if not removed:
            return
        update = np.zeros_like(self.removals)
        for group in removed:
            residual = group.removed_value - self.removals @ group.address
            update += np.outer(group.eviction_gate * residual, group.address)
        self.removals += update / len(removed)


Slots = tuple[tuple[int, int], ...]
Extend = Callable[[Sequence[int], int, Slots], tuple[Sequence[int], Sequence[Group]]]
Score = Callable[[Sequence[tuple[int, Group]], DualDelta, int, float], Sequence[float]]


class SparsePrefix:
    """Per-session sparse KV hook for an engine which supports absolute positions.

    The engine keeps the allocator and synchronization. Call evict at a safe
    boundary and release only the returned slots. Shared slots must remain
    resident until their final owner and GPU reader are gone. The engine passes
    owned group descriptors in completion order, even across a partial group.
    Keep the engine's newly allocated slots provisional until resume succeeds.
    """

    def __init__(self, protected_prompt: int, controller: DualDelta | None = None, score: Score | None = None):
        if protected_prompt < 0 or (controller is None) != (score is None):
            raise ValueError("expected a prompt size and both learned policy components or neither")
        self._protected = min(protected_prompt, PROMPT_CAP)
        self._controller = controller
        self._score = score
        self._tokens: list[int] = []
        self._slots: dict[int, int] = {}
        self._groups: dict[int, Group] = {}

    def visible(self) -> Slots:
        """Return surviving (original RoPE position, physical slot) pairs in order."""
        return tuple((pos, slot) for slot, pos in self._slots.items())

    def resume(self, tokens: Sequence[int], extend: Extend) -> int:
        start = len(self._tokens)
        if len(tokens) < start or any(tokens[i] != token for i, token in enumerate(self._tokens)):
            raise ValueError("input does not extend the session's logical prefix")
        if len(tokens) == start:
            return start
        suffix = tokens[start:]
        slots, groups = extend(suffix, start, self.visible())
        new_slots = set(slots)
        if len(new_slots) != len(suffix) or len(slots) != len(suffix) or any(s in self._slots for s in new_slots):
            raise ValueError("engine must return a distinct unused slot per appended token")
        controller = self._controller
        if controller is not None:
            first = start // GROUP
            if len(groups) != len(tokens) // GROUP - first:
                raise ValueError("engine must return one descriptor per newly completed group")
            for group in groups:
                controller.validate(group)
            for i, group in enumerate(groups, first):
                controller.observe(group)
                self._groups[i * GROUP] = group
        self._slots.update(zip(slots, range(start, len(tokens)), strict=True))
        self._tokens.extend(suffix)
        return start

    def evict(self, tool_rounds: int) -> tuple[int, ...]:
        """Commit removals and return retired physical slots at a study boundary."""
        if tool_rounds < 0:
            raise ValueError("completed tool rounds cannot be negative")
        logical = len(self._tokens)
        controller, score = self._controller, self._score
        if controller is None or score is None or not logical or logical % INTERVAL:
            return ()
        eligible = [(pos, g) for pos, g in self._groups.items()
                    if pos >= self._protected and pos + GROUP <= logical - RECENT]
        if not eligible:
            return ()
        prompt_groups = (self._protected + GROUP - 1) // GROUP
        protected = min(logical, prompt_groups * GROUP + RECENT)
        retention = 0.4 + 0.6 * exp(-tool_rounds / 3)
        target = protected + retention * (logical - protected)
        count = min(len(eligible), floor((len(self._slots) - target) / GROUP))
        if count <= 0:
            return ()
        scores = tuple(score(eligible, controller, logical, retention))
        if len(scores) != len(eligible) or not all(isfinite(z) for z in scores):
            raise ValueError("scorer must return one finite score per eligible group")
        dropped = sorted(range(len(eligible)), key=scores.__getitem__)[:count]
        controller.commit([eligible[i][1] for i in dropped])
        starts = {eligible[i][0] for i in dropped}
        for pos in starts:
            del self._groups[pos]
        retired = tuple(slot for slot, pos in self._slots.items() if pos - pos % GROUP in starts)
        for slot in retired:
            del self._slots[slot]
        return retired
