import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_engine_ratios as cer  # noqa: E402


def legs(arm, n, secs):
    return [{"arm": arm, "n_decode": n, "decode_s": s} for s in secs]


class EngineRatioTest(unittest.TestCase):
    def test_sign_flipped_legs_are_refused_not_a_spurious_pass(self):
        # negative over negative comes out positive: the corrupted shape
        # used to verify as ok
        rows = legs("A", 100, [-2.0, -2.0]) + legs("B", 100, [-1.0])
        with self.assertRaises(ValueError):
            cer.ratio(rows)

    def test_non_finite_leg_values_are_refused(self):
        rows = legs("A", 100, [2.0]) + legs("B", 100, [float("nan")])
        with self.assertRaises(ValueError):
            cer.ratio(rows)
        rows = legs("A", 100, [2.0]) + legs("B", 100, [float("inf")])
        with self.assertRaises(ValueError):
            cer.ratio(rows)

    def test_whole_zero_legs_stay_legal_and_change_nothing(self):
        # the pinned receipts carry 20 of these: n_decode 0 with no decode time
        rows = legs("A", 100, [2.0]) + legs("B", 100, [1.0]) + legs("A", 0, [0.0])
        self.assertAlmostEqual(cer.ratio(rows), 2.0)

    def test_time_without_tokens_or_tokens_without_time_are_refused(self):
        rows = legs("A", 100, [2.0]) + legs("B", 100, [1.0]) + [{"arm": "B", "n_decode": 0, "decode_s": 3.0}]
        with self.assertRaises(ValueError):
            cer.ratio(rows)
        rows = legs("A", 100, [2.0]) + legs("B", 100, [1.0]) + [{"arm": "B", "n_decode": 50, "decode_s": 0.0}]
        with self.assertRaises(ValueError):
            cer.ratio(rows)

    def test_an_arm_that_timed_nothing_is_a_named_refusal_not_a_zero_division(self):
        rows = legs("A", 100, [2.0]) + legs("B", 0, [0.0])
        with self.assertRaises(ValueError):
            cer.ratio(rows)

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
