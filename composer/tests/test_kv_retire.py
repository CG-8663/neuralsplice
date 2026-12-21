"""Tests for the 3-gate hysteresis slot retirement (Workbook #214)."""

import unittest

from hccomposer.kv_retire import (
    GateBand,
    RetirementPolicy,
    SlotRetirement,
    Verdict,
)

# retire-favorable reading: stale, unwritten, scorer-condemned
EVICTABLE = (0.1, 0.1, 0.9)
# keep-favorable reading: fresh, heavily written, scorer-kept
KEPT = (0.9, 0.9, 0.1)
# dead-band reading: inside every gate's hysteresis band
MIDBAND = (0.5, 0.5, 0.5)


class TestGateBand(unittest.TestCase):
    def test_band_edges_must_form_a_dead_band(self):
        with self.assertRaises(ValueError):
            GateBand(retire=0.5, rearm=0.6, higher_retires=True)
        with self.assertRaises(ValueError):
            GateBand(retire=0.6, rearm=0.5, higher_retires=False)
        with self.assertRaises(ValueError):
            GateBand(retire=1.5, rearm=0.4)

    def test_band_sides(self):
        hi = GateBand(retire=0.6, rearm=0.4, higher_retires=True)
        lo = GateBand(retire=0.4, rearm=0.6, higher_retires=False)
        self.assertTrue(hi.on_retire_side(0.9))
        self.assertTrue(hi.on_rearm_side(0.1))
        self.assertFalse(hi.on_retire_side(0.5))
        self.assertFalse(hi.on_rearm_side(0.5))
        self.assertTrue(lo.on_retire_side(0.1))
        self.assertTrue(lo.on_rearm_side(0.9))


class TestSlotRetirement(unittest.TestCase):
    def test_hold_rounds_latches_before_retire(self):
        r = SlotRetirement(RetirementPolicy(hold_rounds=3))
        self.assertIs(r.observe(7, *EVICTABLE), Verdict.ARMED)
        self.assertIs(r.observe(7, *EVICTABLE), Verdict.ARMED)
        self.assertIs(r.observe(7, *EVICTABLE), Verdict.RETIRE)

    def test_all_three_gates_required(self):
        r = SlotRetirement(RetirementPolicy(hold_rounds=2))
        # decay stays fresh — no arming however condemned the rest is
        self.assertIs(r.observe(3, 0.9, 0.1, 0.9), Verdict.KEEP)
        self.assertIs(r.observe(3, 0.9, 0.1, 0.9), Verdict.KEEP)
        self.assertIs(r.observe(3, 0.9, 0.1, 0.9), Verdict.KEEP)

    def test_any_gate_on_rearm_side_resets_the_streak(self):
        r = SlotRetirement(RetirementPolicy(hold_rounds=2))
        r.observe(5, *EVICTABLE)  # streak 1
        self.assertIs(r.observe(5, *KEPT), Verdict.KEEP)  # rearmed, reset
        self.assertIs(r.observe(5, *EVICTABLE), Verdict.ARMED)  # streak 1 again
        self.assertIs(r.observe(5, *EVICTABLE), Verdict.RETIRE)

    def test_dead_band_holds_the_streak(self):
        # mid-band values neither rearm nor disqualify: an armed group
        # keeps accumulating toward the hold threshold.
        r = SlotRetirement(RetirementPolicy(hold_rounds=3))
        r.observe(9, *EVICTABLE)  # streak 1
        self.assertIs(r.observe(9, *MIDBAND), Verdict.ARMED)  # streak 2
        self.assertIs(r.observe(9, *MIDBAND), Verdict.RETIRE)  # streak 3

    def test_dead_band_does_not_arm_a_fresh_group(self):
        r = SlotRetirement(RetirementPolicy(hold_rounds=1))
        self.assertIs(r.observe(2, *MIDBAND), Verdict.KEEP)
        self.assertIs(r.observe(2, *MIDBAND), Verdict.KEEP)

    def test_streak_rebuilds_after_retire_while_still_armed(self):
        r = SlotRetirement(RetirementPolicy(hold_rounds=2))
        r.observe(4, *EVICTABLE)
        self.assertIs(r.observe(4, *EVICTABLE), Verdict.RETIRE)
        # RETIRE reset the streak; the still-armed group re-earns it.
        self.assertIs(r.observe(4, *EVICTABLE), Verdict.ARMED)
        self.assertIs(r.observe(4, *EVICTABLE), Verdict.RETIRE)

    def test_caller_drops_the_key_after_freeing_slots(self):
        r = SlotRetirement(RetirementPolicy(hold_rounds=1))
        self.assertIs(r.observe(6, *EVICTABLE), Verdict.RETIRE)
        r.drop(6)
        self.assertIs(r.observe(6, *MIDBAND), Verdict.KEEP)

    def test_gate_values_must_be_probabilities(self):
        r = SlotRetirement()
        with self.assertRaises(ValueError):
            r.observe(1, -0.1, 0.5, 0.5)
        with self.assertRaises(ValueError):
            r.observe(1, 0.5, 0.5, 1.1)

    def test_drop_is_idempotent_and_clears_state(self):
        r = SlotRetirement(RetirementPolicy(hold_rounds=2))
        r.observe(8, *EVICTABLE)
        self.assertEqual(r.tracked(), 1)
        r.drop(8)
        r.drop(8)
        self.assertEqual(r.tracked(), 0)
        self.assertIs(r.observe(8, *EVICTABLE), Verdict.ARMED)

    def test_groups_track_independently(self):
        r = SlotRetirement(RetirementPolicy(hold_rounds=2))
        r.observe(1, *EVICTABLE)
        self.assertIs(r.observe(2, *KEPT), Verdict.KEEP)
        self.assertIs(r.observe(1, *EVICTABLE), Verdict.RETIRE)


if __name__ == "__main__":
    unittest.main()
