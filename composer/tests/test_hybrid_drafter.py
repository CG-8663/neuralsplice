"""Deterministic tests for the reactive dual-drafter router (virtual time)."""

import unittest

from hccomposer.hybrid_drafter import (
    AdaptiveDepth,
    DrafterKind,
    HybridDrafterConfig,
    HybridDrafterRouter,
    RNG_NAMESPACE_BASE,
    RNG_NAMESPACE_MASK,
    StepObservation,
)

FAST = 40.0   # cheap drafter tok/s
SLOW = 20.0   # full drafter tok/s when slower
FAST_FULL = 60.0  # full drafter tok/s when faster than cheap


def obs(pos: int, accepted: float, drafted: int, active: float = FAST,
        inactive: float = SLOW) -> StepObservation:
    return StepObservation(pos, accepted, drafted, active, inactive)


class TestHybridDrafter(unittest.TestCase):
    def test_in_window_zero_acceptance_never_triggers(self):
        r = HybridDrafterRouter()
        for i in range(100):
            d = r.step(obs(pos=1000, accepted=0, drafted=4))
            self.assertIs(d.active, DrafterKind.CHEAP)
            self.assertFalse(d.probing)

    @staticmethod
    def _run(r: HybridDrafterRouter, n: int, pos: int, active: float, inactive: float):
        return [r.step(obs(pos=pos + i, accepted=0, drafted=4,
                           active=active, inactive=inactive)) for i in range(n)]

    def test_decay_past_edge_probes_then_locks_faster_full(self):
        r = HybridDrafterRouter()
        decisions = self._run(r, 30, 2100, FAST, FAST_FULL)
        trig = next(i for i, d in enumerate(decisions) if d.probing)
        res = next(i for i in range(trig + 1, len(decisions)) if not decisions[i].probing)
        self.assertEqual(res - trig, r.cfg.probe_steps)      # probe runs its window
        self.assertIs(decisions[res].active, DrafterKind.FULL)  # 60 >= 40 * 1.03
        self.assertTrue(decisions[res].switched)

    def test_probe_locks_back_to_cheap_when_candidate_slower(self):
        r = HybridDrafterRouter()
        decisions = self._run(r, 30, 2100, FAST, SLOW)
        trig = next(i for i, d in enumerate(decisions) if d.probing)
        res = next(i for i in range(trig + 1, len(decisions)) if not decisions[i].probing)
        self.assertIs(decisions[res].active, DrafterKind.CHEAP)  # 20 < 40 * 1.03
        self.assertFalse(decisions[res].switched)

    def test_cooldown_blocks_immediate_retrigger(self):
        cfg = HybridDrafterConfig()
        r = HybridDrafterRouter(cfg)
        pos = 2100
        decisions = []
        # past the edge, zero acceptance: trigger -> probe -> lock full
        decisions += self._run(r, 30, pos, FAST, FAST_FULL)
        self.assertTrue(any(d.switched for d in decisions))
        # drive through the cooldown: a re-probe may only fire once the full
        # cooldown has elapsed since the lock
        reprobe_step = None
        for k in range(cfg.cooldown_steps + 12):
            since_before = r.steps_since_decision
            d = r.step(obs(pos=pos + 30 + k, accepted=0, drafted=4,
                           active=FAST_FULL, inactive=FAST))
            if d.probing:
                reprobe_step = k
                self.assertGreaterEqual(since_before, cfg.cooldown_steps,
                                        "re-probe fired inside the cooldown")
                break
        self.assertIsNotNone(reprobe_step, "decay should re-probe after cooldown")

    def test_depth_scaled_trigger_never_trips_on_single_draft(self):
        cfg = HybridDrafterConfig()
        r = HybridDrafterRouter(cfg, max_drafts=1)
        pos = 3000
        # 1/1 acceptance = 1.0 per step, above min(1.35, 0.65*1)=0.65 -> no probe
        for i in range(40):
            d = r.step(obs(pos=pos + i, accepted=1, drafted=1))
            self.assertFalse(d.probing)

    def test_handoff_resets_adaptive_depth(self):
        depth = AdaptiveDepth(4)
        depth.depth = 4
        depth.latency_ewma = 9.9
        depth.acceptance_ewma = 0.1
        depth.reset_for_drafter_switch()
        self.assertEqual((depth.depth, depth.latency_ewma, depth.acceptance_ewma),
                         (1, 0.0, 0.0))

    def test_rng_namespaces_bit_disjoint(self):
        r = HybridDrafterRouter()
        for count in (1, 7, 1024, RNG_NAMESPACE_MASK):
            full = r.allocate_rng_slots(DrafterKind.FULL, count % 97 + 1)
            cheap = r.allocate_rng_slots(DrafterKind.CHEAP, count % 89 + 1)
            for s in full:
                self.assertTrue(RNG_NAMESPACE_BASE[DrafterKind.FULL] <= s <= 0x7FFF_FFFF)
            for s in cheap:
                self.assertTrue(s >= RNG_NAMESPACE_BASE[DrafterKind.CHEAP])
        self.assertTrue(RNG_NAMESPACE_BASE[DrafterKind.CHEAP]
                        > RNG_NAMESPACE_BASE[DrafterKind.FULL] + RNG_NAMESPACE_MASK)

    def test_rng_slots_advance_by_count_not_count_squared(self):
        r = HybridDrafterRouter()
        slots = r.allocate_rng_slots(DrafterKind.FULL, 5)
        self.assertEqual(len(set(slots)), 5)
        self.assertEqual(r.rng_counters[DrafterKind.FULL], 5)
        more = r.allocate_rng_slots(DrafterKind.FULL, 3)
        self.assertEqual(r.rng_counters[DrafterKind.FULL], 8)
        self.assertFalse(set(slots) & set(more))

    def test_deterministic_same_inputs_same_decisions(self):
        def run():
            r = HybridDrafterRouter()
            out = []
            pos = 2100
            for i in range(30):
                d = r.step(obs(pos=pos + i, accepted=0, drafted=4))
                out.append((d.active, d.probing))
            return out
        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()


class TestDepthTriggerAndRngSlots(unittest.TestCase):
    def test_trigger_threshold_is_callable_per_request(self):
        cfg = HybridDrafterConfig()
        self.assertEqual(cfg.trigger_threshold(1), 0.65)
        self.assertEqual(cfg.trigger_threshold(4), min(1.35, 0.65 * 4))
        self.assertEqual(cfg.trigger_threshold(8), 1.35)

    def test_allocate_rng_slots_advances_once_per_slot(self):
        r = HybridDrafterRouter()
        seen = set()
        for _ in range(20):
            slots = r.allocate_rng_slots(DrafterKind.FULL, 7)
            self.assertEqual(len(slots), 7)
            self.assertEqual(len(set(slots)), 7)
            self.assertFalse(seen & set(slots))
            seen.update(slots)
        self.assertEqual(len(seen), 140)


if __name__ == "__main__":
    unittest.main()
