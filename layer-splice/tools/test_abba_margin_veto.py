#!/usr/bin/env python3
"""Tests for abba_margin_veto's summary math: the reported median is a real
median (with the default --reps 2 the old upper-middle pick was just the
max of the two runs, inflating every arm and skewing the speedup ratio),
and a run whose tokens are a strict prefix of the reference is 'diverged',
not 'exact' — zip() stops at the shorter sequence.

Run: python3 -m unittest test_abba_margin_veto -v   (from layer-splice/tools/)
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import abba_margin_veto as abba


class TestParityDetail(unittest.TestCase):
    def test_identical_tokens_are_exact(self):
        d = abba._parity_detail([1, 2, 3], [1, 2, 3], [0.9] * 3, [0.8] * 3)
        self.assertEqual(d, {"verdict": "exact", "n_diff": 0, "first_diff": None})

    def test_a_mid_diff_is_diverged_or_near_tie_by_the_gap(self):
        d = abba._parity_detail([1, 9, 3], [1, 2, 3], [0.9, 0.9], [0.2, 0.8])
        self.assertEqual(d["verdict"], "near_tie")  # ref gap before the diff: 0.2 <= 0.5
        self.assertEqual(d["n_diff"], 1)
        self.assertEqual(d["first_diff"],
                         {"pos": 1, "got": 9, "ref": 2, "gap": 0.9, "ref_gap": 0.2})
        d = abba._parity_detail([1, 9, 3], [1, 2, 3], [0.9], [0.8])
        self.assertEqual(d["verdict"], "diverged")

    def test_a_strict_prefix_run_is_diverged_not_exact(self):
        # The bug: zip() never compared the missing tail, so a truncated
        # specveto run read "exact" and kept specveto_exact/parity_0diff_all
        # true while the row's own parity_0diff flag said the tokens differ.
        d = abba._parity_detail([1, 2], [1, 2, 3, 4], [0.9] * 4, [0.8] * 4)
        self.assertEqual(d["verdict"], "diverged")
        self.assertEqual(d["n_diff"], 2)
        self.assertEqual(d["first_diff"], {"pos": 2, "got": None, "ref": 3})

    def test_extra_tokens_past_the_reference_count_too(self):
        d = abba._parity_detail([1, 2, 3, 4], [1, 2], [], [])
        self.assertEqual(d["verdict"], "diverged")
        self.assertEqual(d["n_diff"], 2)
        self.assertEqual(d["first_diff"], {"pos": 2, "got": 3, "ref": None})

    def test_a_diff_before_the_mismatching_tail_still_reports_its_gap(self):
        d = abba._parity_detail([1, 9, 3], [1, 2, 3, 4, 5], [0.9, 0.9], [0.9, 0.9])
        self.assertEqual(d["verdict"], "diverged")  # gap 0.9 > 0.5
        self.assertEqual(d["n_diff"], 3)
        self.assertEqual(d["first_diff"]["pos"], 1)


class TestMedian(unittest.TestCase):
    def test_even_rep_counts_average_the_two_middles(self):
        # --reps 2 is the default: the old tps_s[len//2] returned the max.
        self.assertEqual(abba._median([10.0, 14.0]), 12.0)
        self.assertEqual(abba._median([10.0, 14.0, 12.0]), 12.0)

    def test_the_two_rep_median_is_not_either_run(self):
        # A specveto pair 12.0/14.0 against a reference pair 10.0/14.0:
        # upper-middle gave 14/14 = 1.0x, the real medians give 13/12 = 1.083x.
        self.assertEqual(abba._median([12.0, 14.0]) / abba._median([10.0, 14.0]),
                         13.0 / 12.0)

    def test_no_runs_is_none(self):
        self.assertIsNone(abba._median([]))


if __name__ == "__main__":
    unittest.main()
