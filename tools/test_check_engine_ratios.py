import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_engine_ratios as cer  # noqa: E402


def legs(arm, n, secs):
    return [{"arm": arm, "n_decode": n, "decode_s": s} for s in secs]


class EngineRatioTest(unittest.TestCase):
    def test_ratio_is_decode_rate_of_managed_over_plain(self):
        rows = legs("A", 100, [2.0, 2.0]) + legs("B", 100, [1.0, 1.0]) + [{"arm": "S", "n_decode": 100, "decode_s": 9.0}]
        self.assertAlmostEqual(cer.ratio(rows), 2.0)  # stock legs are ignored

    def test_prefill_is_not_in_the_rate(self):
        rows = legs("A", 100, [2.0]) + legs("B", 100, [2.0])
        for r in rows:
            r["prefill_s"] = 30.0 if r["arm"] == "B" else 1.0
        self.assertAlmostEqual(cer.ratio(rows), 1.0)

    def test_missing_arm_is_refused(self):
        with self.assertRaises(ValueError):
            cer.ratio(legs("A", 100, [2.0]))

    def test_every_pinned_engine_row_agrees_with_its_receipt(self):
        self.assertEqual(cer.main(), 0)


if __name__ == "__main__":
    unittest.main()
