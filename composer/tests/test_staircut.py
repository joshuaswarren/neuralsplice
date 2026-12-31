"""Tests for the clean-room StairCut verify-width pricer."""

import unittest

from hccomposer.staircut import (
    CUT_NODES,
    QCalibration,
    StairTable,
    best_cut,
    cut_ends,
    expected_committed,
    price_chain,
    price_tree,
)

# The published NVFP4 staircase shape (paper's medians at 1k context):
# rows 8/16 nearly flat, then two jumps — the measured step pattern the
# pricer exists to exploit.
TABLE = StairTable(((8, 75.5), (16, 74.4), (24, 83.1), (32, 87.8)))


class TestStairTable(unittest.TestCase):
    def test_step_lookup_covers_below_max_rows(self):
        self.assertEqual(TABLE.verify_ms(8), 75.5)
        self.assertEqual(TABLE.verify_ms(5), 75.5)  # same tile
        self.assertEqual(TABLE.verify_ms(16), 74.4)
        self.assertEqual(TABLE.verify_ms(9), 74.4)
        self.assertEqual(TABLE.verify_ms(32), 87.8)

    def test_out_of_range_rows_rejected(self):
        with self.assertRaises(ValueError):
            TABLE.verify_ms(33)
        with self.assertRaises(ValueError):
            TABLE.verify_ms(0)

    def test_table_must_be_sorted_and_nonempty(self):
        with self.assertRaises(ValueError):
            StairTable(())
        with self.assertRaises(ValueError):
            StairTable(((16, 1.0), (8, 1.0)))
        with self.assertRaises(ValueError):
            StairTable(((8, -1.0),))


class TestPricing(unittest.TestCase):
    def test_expected_committed_bonds_q_mass(self):
        self.assertEqual(expected_committed(2.0, 7), 3.0)
        self.assertEqual(expected_committed(9.9, 7), 8.0)  # capped at kept
        self.assertEqual(expected_committed(0.0, 7), 1.0)

    def test_flat_stretch_pays_for_extra_rows(self):
        # verify(8) > verify(16): keeping q-rich nodes 8..15 is free.
        q = tuple(0.9 for _ in range(15))
        narrow = price_tree(8, sum(q[:7]), 7, TABLE, draft_ms=5.0, commit_ms=3.0)
        wide = price_tree(16, sum(q), 15, TABLE, draft_ms=5.0, commit_ms=3.0)
        self.assertGreater(wide, narrow)

    def test_tile_jump_punishes_thin_q(self):
        # near-zero q past node 15: the 83.1ms step buys nothing.
        q = tuple([0.9] * 7 + [0.01] * 17)
        mid = price_tree(16, sum(q[:15]), 15, TABLE, draft_ms=5.0, commit_ms=3.0)
        far = price_tree(24, sum(q[:23]), 23, TABLE, draft_ms=5.0, commit_ms=3.0)
        self.assertGreater(mid, far)

    def test_chain_pays_rollback_on_rejection_only(self):
        cheap = price_chain(8, 3.0, 7, TABLE, 5.0, rollback_ms=20.0, reject_prob=0.0)
        dear = price_chain(8, 3.0, 7, TABLE, 5.0, rollback_ms=20.0, reject_prob=0.9)
        self.assertGreater(cheap, dear)
        with self.assertRaises(ValueError):
            price_chain(8, 1.0, 7, TABLE, 5.0, 20.0, reject_prob=1.5)


class TestBestCut(unittest.TestCase):
    def test_cut_ends(self):
        self.assertEqual(cut_ends(4), (4,))
        self.assertEqual(cut_ends(8), (7, 8))
        self.assertEqual(cut_ends(20), (7, 15, 20))
        self.assertEqual(cut_ends(31), (7, 15, 23, 31))
        self.assertEqual(cut_ends(64), (*CUT_NODES, 64))
        with self.assertRaises(ValueError):
            cut_ends(0)

    def test_best_cut_picks_15_on_flat_stretch(self):
        # q mass continues past node 7 but dies before 20: the 16-row
        # step is cheaper than the 8-row one, the 24-row step buys
        # nothing.
        cut = best_cut(tuple([0.9] * 15 + [0.05] * 5), TABLE, 5.0, 3.0)
        self.assertEqual(cut.kept, 15)
        self.assertEqual(cut.rows, 16)

    def test_best_cut_picks_7_when_verify_steps_up(self):
        # A rising staircase (no flat stretch): extra zero-q nodes only
        # cost verify time.
        rising = StairTable(((8, 30.0), (16, 60.0), (24, 90.0), (32, 120.0)))
        q = tuple([0.9] * 7 + [0.0] * 13)
        cut = best_cut(q, rising, 5.0, 3.0)
        self.assertEqual(cut.kept, 7)

    def test_best_cut_takes_whole_small_candidate(self):
        cut = best_cut((0.5,) * 4, TABLE, 5.0, 3.0)
        self.assertEqual(cut.kept, 4)

    def test_best_cut_rejects_bad_q(self):
        with self.assertRaises(ValueError):
            best_cut((), TABLE, 5.0, 3.0)
        with self.assertRaises(ValueError):
            best_cut((1.2,), TABLE, 5.0, 3.0)
        # NaN passes both q < 0 and q > 1, so a NaN score in admission order
        # used to poison the prefix sums and crash best_cut on its assert.
        with self.assertRaises(ValueError):
            best_cut((0.5, float("nan"), 0.4), TABLE, 5.0, 3.0)

    def test_best_cut_optional_recovery_hook(self):
        class _Action:
            def __init__(self, name: str) -> None:
                self.name = name

        class _Recovery:
            def __init__(self, name: str | None = None, **flags: bool) -> None:
                self.action = _Action(name) if name is not None else None
                self._flags = flags

            def to_advisory_flags(self) -> dict[str, bool]:
                return dict(self._flags)

        q = tuple([0.9] * 15 + [0.05] * 5)
        normal = best_cut(q, TABLE, 5.0, 3.0)
        self.assertEqual(normal.kept, 15)

        for benign in (_Recovery("NONE"), _Recovery("NUDGE_PENALTY"), _Recovery(disable_spec=False)):
            self.assertEqual(best_cut(q, TABLE, 5.0, 3.0, recovery=benign), normal)

        for stop in (
            _Recovery("DISABLE_SPEC"),
            _Recovery("STAIRCUT_EARLY_EXIT"),
            _Recovery("FAILOVER_FLAGSHIP"),
            _Recovery(disable_spec=True),
            _Recovery(staircut_early_exit=True),
            _Recovery(failover_flagship=True),
        ):
            cut = best_cut(q, TABLE, 5.0, 3.0, recovery=stop)
            self.assertEqual(cut.kept, 0)
            self.assertEqual(cut.rows, 1)
            self.assertEqual(cut.sum_q, 0.0)
            self.assertGreater(cut.tokens_per_ms, 0.0)

        with self.assertRaises(ValueError):
            best_cut((0.5, float("nan")), TABLE, 5.0, 3.0, recovery=_Recovery("STAIRCUT_EARLY_EXIT"))


class TestQCalibration(unittest.TestCase):
    def test_scale_caps_at_one(self):
        cal = QCalibration()
        self.assertEqual(cal.scaled(2.0), 1.0)

    def test_learned_ratio_moves_toward_measured(self):
        cal = QCalibration(alpha=0.5)
        cal.update(predicted_committed=4.0, realized_committed=1.0)
        self.assertAlmostEqual(cal.c, 0.625)  # 1.0 + 0.5*(0.25-1.0)
        self.assertAlmostEqual(cal.scaled(0.8), min(1.0, 0.8 * 0.625))

    def test_overdelivery_does_not_inflate_past_one(self):
        cal = QCalibration(alpha=1.0)
        cal.update(predicted_committed=2.0, realized_committed=4.0)
        self.assertEqual(cal.c, 1.0)  # measured capped at 1

    def test_bad_inputs_rejected(self):
        cal = QCalibration()
        with self.assertRaises(ValueError):
            cal.update(0.0, 1.0)
        with self.assertRaises(ValueError):
            cal.update(2.0, -1.0)
        with self.assertRaises(ValueError):
            QCalibration(alpha=0.0)

    def test_nan_q_never_scores_as_perfect(self):
        # min(1.0, nan) returns 1.0, so an unguarded NaN drafter score used
        # to come out of scaled() as a perfect admission score.  It is
        # refused by name now.
        cal = QCalibration()
        with self.assertRaises(ValueError):
            cal.scaled(float("nan"))
        with self.assertRaises(ValueError):
            cal.scaled(float("inf"))

    def test_nan_prediction_never_drifts_the_scale(self):
        # nan <= 0 is False, so the old guard passed a NaN prediction, and
        # min(1.0, realized/nan) is 1.0 - every NaN round drifted the EMA up
        # toward a confident calibration.  Refused by name now.
        cal = QCalibration()
        with self.assertRaises(ValueError):
            cal.update(predicted_committed=float("nan"), realized_committed=1.0)
        with self.assertRaises(ValueError):
            cal.update(predicted_committed=4.0, realized_committed=float("nan"))
        with self.assertRaises(ValueError):
            cal.update(predicted_committed=float("inf"), realized_committed=1.0)
        self.assertEqual(cal.c, 1.0)  # untouched by the refused rounds

    def test_calibration_rejects_nonfinite_construction(self):
        with self.assertRaises(ValueError):
            QCalibration(c=float("nan"))
        with self.assertRaises(ValueError):
            QCalibration(floor=float("inf"))
        with self.assertRaises(ValueError):
            QCalibration(floor=1.5)


if __name__ == "__main__":
    unittest.main()
