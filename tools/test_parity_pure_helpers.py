"""Pure parity-harness helper pins: the margin-veto trainer, the top-2
margin extraction, and the receipt cost summarizer.

Three parity tools carry small pure functions behind their GPU/network
plumbing; these pins make the math contracts explicit and reproducible:

- eval_margin_veto.feats: the exact feature vector per round (previous
  matched-fraction starts at 1.0, the zero-run counter saturates at 8),
  with labels 1.0 exactly on a zero-match round;
- eval_margin_veto.train_logreg: same seed -> identical weights (the
  receipt-reproducibility contract), different seed -> different init,
  and the clipped sigmoid keeps a degenerate input finite;
- margin_collect.margins_of: top-2 probabilities on a hand-computed
  softmax (0.25 and the 0.125 gap), exact ties giving a 0.0 gap;
- verify_cost_fit.summarize: plain-ms mean, rows/round and ms/round over
  B-leg aggregates, list-vs-rows-dict inputs, missing files -> None.

margin_collect imports mlx at module scope; its tests skip on hosts
without it, matching how the tool itself refuses to run there.
"""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


veto = _load("eval_margin_veto")
cost = _load("verify_cost_fit")
try:
    mcollect = _load("margin_collect")
    HAVE_MLX = True
except ImportError:
    HAVE_MLX = False


class Feats(unittest.TestCase):
    def test_one_feature_row_per_round_with_prev_and_run(self):
        doc = {"rounds": [
            {"margins": [[2.0, 0.5], [1.0, 0.5]], "offered": 4, "matched": 3},
            {"margins": [[2.0, 1.0]], "offered": 2, "matched": 0},
            {"margins": [[2.0, 1.0]], "offered": 2, "matched": 0},
        ]}
        X, y = veto.feats(doc)
        self.assertEqual(X.shape, (3, 6))
        # round 0: prev starts at 1.0, zero-run counts PRIOR zero rounds
        self.assertEqual(X[0, 0], 1.5)            # mean p1
        self.assertEqual(X[0, 1], 1.0)            # min p1
        self.assertEqual(X[0, 4], 1.0)            # prev = 1.0
        self.assertEqual(X[0, 5], 0.0)            # no prior zero rounds
        # round 1: prev = round0 matched/offered = 3/4; round0 was no-zero,
        # so the run counter is still 0 at round 1's feature row
        self.assertEqual(X[1, 4], 0.75)
        self.assertEqual(X[1, 5], 0.0)
        # round 2: one prior zero-match round -> the counter has begun
        self.assertEqual(X[2, 5], 1 / 8)
        np.testing.assert_array_equal(y, [0.0, 1.0, 1.0])

    def test_zero_run_saturates_at_eight(self):
        doc = {"rounds": [
            {"margins": [[1.0, 0.0]], "offered": 1, "matched": 0},
        ] * 10}
        X, _ = veto.feats(doc)
        self.assertEqual(X[-1, 5], 1.0)           # min(run, 8) / 8
        self.assertEqual(X[7, 5], 7 / 8)          # unsaturated before cap

    def test_labels_fire_only_on_zero_matches(self):
        doc = {"rounds": [
            {"margins": [[1.0, 0.0]], "offered": 4, "matched": 1},
            {"margins": [[1.0, 0.0]], "offered": 4, "matched": 0},
            {"margins": [[1.0, 0.0]], "offered": 4, "matched": 4},
        ]}
        _, y = veto.feats(doc)
        np.testing.assert_array_equal(y, [0.0, 1.0, 0.0])


class TrainLogreg(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = rng.normal(size=(12, 6))
        self.y = (self.X[:, 0] > 0).astype(float)

    def test_same_seed_is_bit_identical(self):
        Wa, ba = veto.train_logreg(self.X, self.y, seed=7)
        Wb, bb = veto.train_logreg(self.X, self.y, seed=7)
        np.testing.assert_array_equal(Wa, Wb)
        self.assertEqual(ba, bb)

    def test_different_seed_differs(self):
        Wa, _ = veto.train_logreg(self.X, self.y, seed=7)
        Wc, _ = veto.train_logreg(self.X, self.y, seed=8)
        self.assertFalse(np.allclose(Wa, Wc))

    def test_degenerate_input_moves_bias_toward_the_labels(self):
        X = np.zeros((4, 3))
        y = np.ones(4)
        W, b = veto.train_logreg(X, y, epochs=5)
        self.assertTrue(np.isfinite(W).all())
        self.assertTrue(np.isfinite(b))
        self.assertGreater(b, 0)  # predictions climb toward the labels
        self.assertGreater(veto.sigmoid(b), 0.5)


class Sigmoid(unittest.TestCase):
    def test_midpoint_and_saturation(self):
        self.assertEqual(veto.sigmoid(0.0), 0.5)
        self.assertLess(veto.sigmoid(-1e6), 1e-8)   # clip keeps it finite
        self.assertGreater(veto.sigmoid(1e6), 1 - 1e-8)


@unittest.skipUnless(HAVE_MLX, "margin_collect imports mlx at module scope")
class MarginsOf(unittest.TestCase):
    def test_hand_computed_softmax(self):
        # v = [ln4, ln2, ln1, ln1] -> p = [.5, .25, .125, .125]
        v = np.array([np.log(4), np.log(2), np.log(1), np.log(1)])
        top, p2, gap = mcollect.margins_of(v)
        self.assertEqual(top, 0)
        self.assertEqual(p2, 0.25)
        self.assertEqual(gap, 0.125)

    def test_exact_top2_tie_gives_zero_gap(self):
        v = np.array([3.0, 2.0, 2.0])
        _, p2, gap = mcollect.margins_of(v)
        self.assertEqual(gap, 0.0)
        self.assertGreater(p2, 0.0)


class Summarize(unittest.TestCase):
    def _rows_file(self, rows):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        p = Path(d.name) / "rows.json"
        p.write_text(json.dumps(rows), encoding="utf-8")
        return p

    def test_hand_case_plain_ms_rows_per_round_and_ms_per_round(self):
        rows = [
            {"arm": "A", "n_decode": 100, "decode_s": 0.5},
            {"arm": "B", "rounds": 2, "verify_rows": 4, "verify_us": 2000},
            {"arm": "B", "rounds": 3, "verify_rows": 6, "verify_us": 3000},
        ]
        out = cost.summarize(self._rows_file(rows))
        self.assertEqual(out, (5.0, 2.0, 1.0, 2))

    def test_rows_dict_wrapper_is_accepted(self):
        rows = {"rows": [{"arm": "A", "n_decode": 10, "decode_s": 0.01},
                         {"arm": "B", "rounds": 1, "verify_rows": 2,
                          "verify_us": 5000}]}
        out = cost.summarize(self._rows_file(rows))
        self.assertEqual(out[0], 1.0)
        self.assertEqual(out[2], 5.0)

    def test_missing_file_and_empty_arms_are_none(self):
        self.assertIsNone(cost.summarize(Path("/nonexistent/x.json")))
        self.assertIsNone(cost.summarize(self._rows_file(
            [{"arm": "A", "n_decode": 10, "decode_s": 0.01}])))  # no B legs


if __name__ == "__main__":
    unittest.main()
