"""Reactive dual-drafter arbitration (aurora-lily#140 pattern).

Two drafters of different cost/acceptance profiles — a cheap sliding-
window drafter (DFlash2 analog) and an expensive full-context MTP head
— run with the cheap one active by default. Acceptance decay past the
window edge triggers a fixed probe of the expensive drafter; whichever
measured faster locks, with a cooldown between decisions. The inactive
drafter's caller keeps its cache warm, so a handoff is free.

Pure and deterministic: no clocks, no sleeps — the caller drives steps
and supplies measurements. Ported constants are the measured defaults
from aurora-lily#140 (commits 2410635a, c7cbf36b).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal


class DrafterKind(Enum):
    CHEAP = "cheap"          # sliding-window block-diffusion (DFlash2 analog)
    FULL = "full"            # full-context MTP head


# Bit-disjoint proposal RNG namespaces: target draws [0x0000_0000,
# 0x3FFF_FFFF], full MTP [0x4000_0000, 0x7FFF_FFFF], cheap
# [0xC000_0000, 0xFFFF_FFFF]. A drafter never allocates across its
# range boundary, so sampled draws can never alias across drafters.
RNG_NAMESPACE_MASK = 0x3FFF_FFFF
RNG_NAMESPACE_BASE = {DrafterKind.FULL: 0x4000_0000, DrafterKind.CHEAP: 0xC000_0000}


@dataclass(frozen=True)
class HybridDrafterConfig:
    window_edge_pos: int = 2048
    ewma_decay: float = 0.88
    trigger_acc_per_step: float = 1.35
    min_decide_steps: int = 8
    probe_steps: int = 6
    lock_win_frac: float = 0.03
    cooldown_steps: int = 24
    depth_trigger_frac: float = 0.65

    @property
    def trigger_threshold(self, max_drafts: int = 4) -> float:
        """Depth-scaled trigger: min(1.35, 0.65 * max_drafts) — a 1-draft
        request at 100% acceptance can never spuriously probe."""
        return min(self.trigger_acc_per_step, self.depth_trigger_frac * max_drafts)


@dataclass
class AdaptiveDepth:
    """Per-drafter depth controller, reset wholesale on handoff."""

    max_drafts: int
    enabled: bool = True
    depth: int = 1
    latency_ewma: float = 0.0
    acceptance_ewma: float = 0.0

    def reset_for_drafter_switch(self) -> None:
        """Full reset so the previous drafter's low-acceptance stretch
        cannot bias the new drafter's initial probe depth."""
        fresh = AdaptiveDepth(self.max_drafts, self.enabled)
        self.depth = fresh.depth
        self.latency_ewma = fresh.latency_ewma
        self.acceptance_ewma = fresh.acceptance_ewma


@dataclass
class StepObservation:
    """What one neural step produced."""

    pos: int                       # context position after the step
    accepted: int                  # drafts accepted this step
    drafted: int                   # drafts proposed this step
    active_tok_s: float            # active drafter's measured throughput
    inactive_tok_s: float          # inactive drafter's last measured throughput


@dataclass
class Decision:
    active: DrafterKind
    switched: bool
    probing: bool
    rng_slots: tuple[int, ...] = field(default_factory=tuple)


@dataclass
class _Probe:
    remaining: int
    samples_active: list[float]
    samples_candidate: list[float]


class HybridDrafterRouter:
    """Arbitrates between the cheap and full drafters."""

    def __init__(self, cfg: HybridDrafterConfig | None = None, max_drafts: int = 4) -> None:
        self.cfg = cfg or HybridDrafterConfig()
        self.max_drafts = max_drafts
        self.active = DrafterKind.CHEAP
        self.pos = 0
        self.acceptance_ewma: float | None = None
        self.steps_since_decision = 0
        self.decided_once = False
        self.probe: _Probe | None = None
        self.depth = AdaptiveDepth(max_drafts)
        self.rng_counters: dict[DrafterKind, int] = {
            DrafterKind.CHEAP: 0,
            DrafterKind.FULL: 0,
        }

    def allocate_rng_slots(self, drafter: DrafterKind, count: int) -> tuple[int, ...]:
        base = RNG_NAMESPACE_BASE[drafter]
        slots = []
        for _ in range(count):
            self.rng_counters[drafter] = (self.rng_counters[drafter] + count) & RNG_NAMESPACE_MASK
            slots.append(base | self.rng_counters[drafter])
        return tuple(slots)

    def _ewma_update(self, accepted_per_step: float) -> float:
        if self.acceptance_ewma is None:
            self.acceptance_ewma = accepted_per_step
        else:
            d = self.cfg.ewma_decay
            self.acceptance_ewma = d * self.acceptance_ewma + (1 - d) * accepted_per_step
        return self.acceptance_ewma

    def step(self, obs: StepObservation) -> Decision:
        self.pos = obs.pos
        self.steps_since_decision += 1
        switched = False

        if self.probe is not None:
            # shadow-mode probe: the candidate's throughput is being sampled;
            # the active drafter keeps working (its cache stays warm upstream)
            self.probe.samples_active.append(obs.active_tok_s)
            self.probe.samples_candidate.append(obs.inactive_tok_s)
            self.probe.remaining -= 1
            if self.probe.remaining > 0:
                return Decision(self.active, False, True)
            candidate = DrafterKind.FULL if self.active is DrafterKind.CHEAP else DrafterKind.CHEAP
            mean_active = sum(self.probe.samples_active) / len(self.probe.samples_active)
            mean_cand = sum(self.probe.samples_candidate) / len(self.probe.samples_candidate)
            self.probe = None
            self.steps_since_decision = 0
            self.decided_once = True
            if mean_cand >= mean_active * (1 + self.cfg.lock_win_frac):
                self._handoff(candidate)
                switched = True
            return Decision(self.active, switched, probing=False)

        in_window = self.pos <= self.cfg.window_edge_pos
        acc_per_step = obs.accepted / max(obs.drafted, 1)
        self._ewma_update(acc_per_step)
        threshold = min(self.cfg.trigger_acc_per_step,
                        self.cfg.depth_trigger_frac * self.max_drafts)
        # the cooldown gates RE-decisions; the first decision only
        # waits for the decide-window
        cooled = not self.decided_once or self.steps_since_decision > self.cfg.cooldown_steps
        if (self.acceptance_ewma is not None
                and not in_window
                and cooled
                and self.steps_since_decision >= self.cfg.min_decide_steps
                and self.acceptance_ewma < threshold):
            self.probe = _Probe(self.cfg.probe_steps, [], [])
            self.steps_since_decision = 0
            self.decided_once = True
        return Decision(self.active, False, self.probe is not None)

    def _handoff(self, target: DrafterKind) -> None:
        self.active = target
        self.depth.reset_for_drafter_switch()
        self.acceptance_ewma = None
        self.probe = None
