#!/usr/bin/env python3
"""Tests for metacontroller_paired's trace validation: every malformed
record refuses with the named ValueError the module documents — never a
KeyError/TypeError/OverflowError traceback. Covered shapes: missing keys,
non-numeric feature vectors and step times, and numbers that overflow the
float range (a finite 1e300 f[0] makes round() overflow; a 10**400 int
dies inside np.isfinite itself).

Run: python3 -m unittest test_metacontroller_paired -v   (from layer-splice/tools/)
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import metacontroller_paired as mc


def _ep(position, **over):
    ep = {"f": [position / 8192] + [0.0] * 7, "step_ms": 1.0, "parity_ok": 1,
          "action_id": 0, "offered": 0, "matched": 0, "accepted": 1,
          "coherence_ok": 1, "request": "r1"}
    ep.update(over)
    return ep


def _row(k=0, **over):
    row = {"arm": k, "split": "dev", "request_id": "r1",
           "input_ids": [10, 11, 12], "token_ids": [10, 11, 12, 13],
           "episodes": [_ep(3), _ep(4), _ep(5)]}
    row.update(over)
    return row


def _panel(**over):
    rows = [_row(k=k) for k in mc.DEPTHS]
    for k, change in over.items():
        rows[int(k)].update(change)
    return rows


class TestCheckStep(unittest.TestCase):
    def test_a_valid_step_passes(self):
        mc.check_step(_ep(3), 3)

    def test_every_malformed_shape_refuses_by_name(self):
        bad_steps = [
            {},                                            # missing f and step_ms
            _ep(3, f=None),                                # f not iterable
            _ep(3, f=[0.0] * 7),                           # f the wrong width
            _ep(3, f=["x"] * 8),                           # f non-numeric
            _ep(3, f=[10 ** 400] + [0.0] * 7),             # f element past float range
            _ep(3, f=[1e300] + [0.0] * 7),                 # finite f[0] whose *8192 overflows round()
            _ep(3, f=[float("nan")] * 8),                  # non-finite f
            _ep(3, step_ms="1"),                           # ms non-numeric
            _ep(3, step_ms=10 ** 400),                     # ms past float range
            _ep(3, step_ms=0.0),                           # ms not positive
            _ep(3, dropped=1),                             # dropped step
            {k: v for k, v in _ep(3).items() if k != "parity_ok"},  # missing parity flag
        ]
        for ep in bad_steps:
            with self.subTest(ep=ep):
                with self.assertRaises(ValueError) as cm:
                    mc.check_step(ep, 3)
                self.assertIn("misaligned", str(cm.exception))

    def test_a_wrong_position_still_refuses(self):
        with self.assertRaises(ValueError):
            mc.check_step(_ep(3), 4)


class TestExamples(unittest.TestCase):
    def test_a_valid_row_yields_its_steps(self):
        self.assertEqual(len(list(mc.examples(_row()))), 3)

    def test_missing_episode_fields_refuse_by_name(self):
        for change, why in (
            ({"episodes": None}, "request episodes"),
            ({"episodes": [_ep(3), "not-a-dict"]}, "request episodes"),
            ({"episodes": [_ep(3), _ep(4, request="other"), _ep(5)]}, "request episodes"),
            ({"episodes": [_ep(3), {k: v for k, v in _ep(4).items() if k != "action_id"}, _ep(5)]},
             "unexpected action"),
            ({"episodes": [_ep(3), {k: v for k, v in _ep(4).items() if k != "offered"}, _ep(5)]},
             "lossless lookup"),
            ({"episodes": [_ep(3), _ep(4, offered=1), _ep(5)]}, "lossless lookup"),
        ):
            with self.subTest(why=why):
                with self.assertRaises(ValueError) as cm:
                    list(mc.examples(_row(**change)))
                self.assertIn(why, str(cm.exception))

    def test_a_missing_coherence_flag_is_not_a_crash(self):
        eps = [_ep(3), {k: v for k, v in _ep(4).items() if k != "coherence_ok"}, _ep(5)]
        steps = list(mc.examples(_row(episodes=eps)))
        self.assertIs(steps[1][4], False)


class TestPanels(unittest.TestCase):
    def test_a_valid_sweep_groups_by_request(self):
        panels = list(mc.panels(_panel()))
        self.assertEqual(len(panels), 1)
        self.assertEqual(set(panels[0]), set(mc.DEPTHS))

    def test_rows_missing_sweep_fields_refuse_by_name(self):
        for change in (
            {k: v for k, v in _row(0).items() if k != "request_id"},
            {k: v for k, v in _row(0).items() if k != "split"},
            {k: v for k, v in _row(0).items() if k != "arm"},
        ):
            with self.subTest(change=change):
                with self.assertRaises(ValueError) as cm:
                    list(mc.panels([change]))
                self.assertIn("unique development arms", str(cm.exception))


class TestTrain(unittest.TestCase):
    def test_an_arm_missing_its_token_fields_is_a_named_mismatch(self):
        rows = _panel()
        del rows[1]["input_ids"]
        with self.assertRaises(ValueError) as cm:
            mc.train(rows, os.devnull)
        self.assertIn("token mismatch", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
