"""Astra composite proof runner contract tests.

Pins the invariants headless: every mechanism arm runs, the copy-span arm is
lossless, the paged pool shares prefix pages, EWMA reset wipes bias, and the
ABBA ordering interleaves arms. No engines spawned.
"""

import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
COMPOSITE_PATH = ROOT / "tools" / "astra_composite.py"


def _load_composite():
    spec = importlib.util.spec_from_file_location("astra_composite", COMPOSITE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ac = _load_composite()


class TestCompositeArms(unittest.TestCase):
    def test_copy_span_arm_is_lossless_and_picks_a_winner(self):
        row = ac.arm_copy_span([1, 2, 3], [1, 2], [1])
        self.assertEqual(row["arm"], "copy_span")
        self.assertTrue(row["lossless"])
        self.assertIn(row["winner"], (0, 1))
        self.assertEqual(row["kept"], 2)  # branch_a keeps 1,2 of the target
        json.dumps(row)  # rows are json.dumps'd by the runner; a bound method
        #                 in any field must fail here, not in the tool

    def test_paged_pool_shares_prefix_pages(self):
        row = ac.arm_paged_pool()
        self.assertEqual(row["arm"], "paged_pool")
        self.assertGreater(row["fetches"][0], 0)  # prefix page fetched, shared
        json.dumps(row)

    def test_ewma_reset_wipes_bias(self):
        row = ac.arm_ewma_switch()
        json.dumps(row)
        self.assertEqual(row["arm"], "ewma_switch")
        self.assertTrue(row["reset_ok"])

    def test_arm_rows_are_json_serializable(self):
        """Every arm's row must survive the report json.dumps — a property
        turning into a method (like trigger_threshold in c8bb512) makes the
        whole run TypeError, not just a wrong value (agent #20)."""
        import json
        for arm in ac.ARMS:
            json.dumps(arm())   # must not raise
        row = ac.arm_ewma_switch()
        self.assertIsInstance(row["trigger"], float,
                              "trigger must be a number, not a bound method")

    def test_preffload_offload_gates(self):
        row = ac.arm_preffload_offload()
        json.dumps(row)
        self.assertEqual(row["arm"], "preffload_offload")
        self.assertTrue(row["gates_ok"])

    def test_all_arms_run_and_report(self):
        rows = [arm() for arm in ac.ARMS]
        self.assertEqual(len(rows), len(ac.ARMS))
        self.assertTrue(all("arm" in r and "wall_s" in r for r in rows))

    def test_abba_ordering_interleaves(self):
        ordered = ac.abba_rows()  # merged surface: no args, genuine mirrored runs
        self.assertEqual(len(ordered), 2 * len(ac.ARMS))
        self.assertEqual([r["arm"] for r in ordered[:len(ac.ARMS)]],
                        [r["arm"] for r in ordered[len(ac.ARMS):][::-1]])

    def test_live_legs_exist_on_disk(self):
        for leg in ac.LIVE_LEGS:
            self.assertTrue((ROOT / leg).exists(), f"missing live leg {leg}")