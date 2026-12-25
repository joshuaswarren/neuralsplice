#!/usr/bin/env python3
"""Tests for train_margin_veto.load_rounds: the mono_ms baseline anchor
must be a positive finite ms/token from every source (path suffix,
--mono-ms, or the in-window probe median). A zero/negative/NaN baseline
either crashes the structural label divide or ships a veto.json whose
threshold was calibrated against nonsense.

Run: python3 -m unittest test_train_margin_veto -v   (from layer-splice/tools/)
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import train_margin_veto as tmv


def write_jsonl(dir_, name, records):
    p = os.path.join(dir_, name)
    with open(p, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return p


class TestMonoMsGate(unittest.TestCase):
    def test_positive_from_flag(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_jsonl(d, "r.jsonl", [{}] * 5)
            rows = tmv.load_rounds([p], 55.2)
            self.assertEqual(len(rows), 5)
            self.assertTrue(all(r["_mono_ms"] == 55.2 for r in rows))

    def test_positive_from_suffix(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_jsonl(d, "r.jsonl", [{}] * 3)
            rows = tmv.load_rounds([f"{p}:41.5"], None)
            self.assertTrue(all(r["_mono_ms"] == 41.5 for r in rows))

    def test_zero_flag_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_jsonl(d, "r.jsonl", [{}] * 5)
            with self.assertRaises(SystemExit) as cm:
                tmv.load_rounds([p], 0.0)
            self.assertIn("mono_ms", str(cm.exception))
            self.assertIn("0.0", str(cm.exception))

    def test_negative_suffix_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_jsonl(d, "r.jsonl", [{}] * 2)
            with self.assertRaises(SystemExit) as cm:
                tmv.load_rounds([f"{p}:-3"], None)
            self.assertIn("mono_ms", str(cm.exception))

    def test_nan_suffix_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_jsonl(d, "r.jsonl", [{}] * 2)
            with self.assertRaises(SystemExit) as cm:
                tmv.load_rounds([f"{p}:nan"], None)
            self.assertIn("mono_ms", str(cm.exception))

    def test_zero_probe_median_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_jsonl(d, "r.jsonl", [
                {"probe": True, "t_round_ms": 0.0},
                {"probe": True, "t_round_ms": -1.0},
                {},
            ])
            with self.assertRaises(SystemExit) as cm:
                tmv.load_rounds([p], None)
            self.assertIn("mono_ms", str(cm.exception))

    def test_missing_baseline_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_jsonl(d, "r.jsonl", [{}] * 2)
            with self.assertRaises(SystemExit) as cm:
                tmv.load_rounds([p], None)
            self.assertIn("mono_ms", str(cm.exception))

    def test_healthy_probe_median_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_jsonl(d, "r.jsonl", [
                {"probe": True, "t_round_ms": 50.0},
                {"probe": True, "t_round_ms": 60.0},
                {"probe": True, "t_round_ms": 55.0},
                {},
            ])
            rows = tmv.load_rounds([p], None)
            self.assertTrue(all(r["_mono_ms"] == 55.0 for r in rows))


if __name__ == "__main__":
    unittest.main()
