"""Tests for benchmarks.ugen300.tiles: plan, TileRunner (incl. decode feature path), quality."""

import json
import unittest

import numpy as np

from benchmarks.ugen300.tiles import TileRunner, plan, quality


def coverage(tiles, width, height):
    grid = np.zeros((height, width), dtype=bool)
    for x1, y1, x2, y2 in tiles:
        grid[y1:y2, x1:x2] = True
    return grid


def bright_box_detector(thresh=128):
    """Toy detector: bounding box of bright pixels in crop coords."""
    def detect(crop):
        mask = crop[:, :, 0] > thresh
        if not mask.any():
            return []
        ys, xs = np.nonzero(mask)
        return [(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1, 0.9, 0)]
    return detect


def counting_detector(output=()):
    calls = []

    def detect(crop):
        calls.append(crop.shape)
        return list(output)

    return detect, calls


class PlanTests(unittest.TestCase):
    def assert_covered(self, tiles, width, height):
        self.assertTrue(coverage(tiles, width, height).all())

    def test_covers_1080p(self):
        tiles = plan(1920, 1080, 640, 64)
        self.assert_covered(tiles, 1920, 1080)
        for t in tiles:
            self.assertIsInstance(t, tuple)
            self.assertTrue(all(isinstance(v, int) for v in t))
            x1, y1, x2, y2 = t
            self.assertTrue(0 <= x1 < x2 <= 1920 and 0 <= y1 < y2 <= 1080)
            self.assertGreater(x2 - x1, 64)
            self.assertGreater(y2 - y1, 64)

    def test_covers_4k(self):
        tiles = plan(3840, 2160, 1024, 128)
        self.assertEqual(len(tiles), 15)
        self.assert_covered(tiles, 3840, 2160)

    def test_exact_fit_full_tiles(self):
        tiles = plan(1280, 1280, 640, 0)
        self.assertEqual(len(tiles), 4)
        self.assertTrue(all(t[2] - t[0] == 640 and t[3] - t[1] == 640 for t in tiles))

    def test_axis_starts_exact_fit(self):
        tiles = plan(1920, 1080, 640, 0)
        self.assertEqual(sorted({t[0] for t in tiles}), [0, 640, 1280])
        self.assertEqual(sorted({t[1] for t in tiles}), [0, 640])
        self.assertEqual(len(tiles), 6)

    def test_single_tile_when_image_smaller_than_tile(self):
        self.assertEqual(plan(500, 400, 640, 0), [(0, 0, 500, 400)])

    def test_heavy_overlap_stride_one(self):
        tiles = plan(5, 3, 3, 2)
        self.assertEqual(sorted(tiles), [(0, 0, 3, 3), (1, 0, 4, 3), (2, 0, 5, 3)])

    def test_clipped_last_tile_exceeds_overlap(self):
        tiles = plan(1300, 640, 640, 320)
        self.assertEqual(sorted({t[0] for t in tiles}), [0, 320, 640, 960])
        self.assertIn((960, 0, 1300, 640), tiles)

    def test_rejects_bad_arguments(self):
        for args in [
            (0, 100, 64, 8), (100, 0, 64, 8), (-5, 100, 64, 8),
            (100, 100, 0, 0), (100, 100, 64, 64), (100, 100, 64, 100), (100, 100, 64, -1),
        ]:
            with self.assertRaises(ValueError):
                plan(*args)
        for args in [(100.0, 100, 64, 8), (100, 100, 64.0, 8), (True, 100, 64, 8), (100, 100, 64, 8.0)]:
            with self.assertRaises(TypeError):
                plan(*args)


class RunnerTests(unittest.TestCase):
    def grid_runner(self, **kw):
        kw.setdefault("key_interval", 3)
        kw.setdefault("threshold", 0.0)
        kw.setdefault("iou", 0.5)
        return TileRunner(plan(128, 128, 64, 16), **kw)  # 9 tiles, 128x128

    def frame(self, w=128, h=128):
        return np.zeros((h, w, 3), dtype=np.uint8)

    def test_key_interval_one_forces_all_tiles(self):
        detect, calls = counting_detector()
        runner = TileRunner(plan(128, 128, 64, 16), key_interval=1, threshold=0.0, iou=0.5)
        counts, inferred_counts = [], []
        for _ in range(2):
            before = len(calls)
            stitched, inferred = runner.run(self.frame(), detect)
            self.assertEqual(stitched, [])
            counts.append(len(calls) - before)
            inferred_counts.append(inferred)
        self.assertEqual(counts, [9, 9])
        self.assertEqual(inferred_counts, [9, 9])  # first frame: 0 skips, len(tiles) inferred

    def test_static_frames_reuse_cache_until_keyframe(self):
        detect, calls = counting_detector()
        runner = self.grid_runner()
        frame = self.frame()
        counts, inferred_counts = [], []
        for _ in range(4):
            before = len(calls)
            _, inferred = runner.run(frame, detect)
            counts.append(len(calls) - before)
            inferred_counts.append(inferred)
        self.assertEqual(counts, [9, 0, 0, 9])
        self.assertEqual(inferred_counts, [9, 0, 0, 9])

    def test_changed_tile_reruns_others_infer(self):
        detect, calls = counting_detector()
        runner = self.grid_runner()
        runner.run(self.frame(), detect)
        changed = self.frame()
        changed[20:40, 70:90] = 200  # inside tile (48, 0) exclusive area only
        results = []
        for _ in range(3):
            before = len(calls)
            _, inferred = runner.run(changed, detect)
            results.append((len(calls) - before, inferred))
        self.assertEqual(results, [(1, 1), (0, 0), (9, 9)])  # third pass is a keyframe

    def test_drift_crosses_threshold_then_quiets(self):
        detect, calls = counting_detector()
        runner = TileRunner(plan(128, 128, 64, 16), key_interval=3, threshold=1.5, iou=0.5)
        runner.run(self.frame(), detect)
        drifted = self.frame()
        counts = []
        for _ in range(4):
            drifted[20:40, 70:90] += 10  # per-frame delta ~0.98 < 1.5, two frames ~1.95 > 1.5
            before = len(calls)
            _, inferred = runner.run(drifted, detect)
            counts.append((len(calls) - before, inferred))
        self.assertEqual(counts, [(0, 0), (1, 1), (9, 9), (0, 0)])  # frame 3 is a keyframe

    def test_delta_equal_to_threshold_is_static(self):
        detect, calls = counting_detector()
        runner = TileRunner([(0, 0, 64, 64)], key_interval=4, threshold=1.0, iou=0.5)
        frame = self.frame(64, 64)
        runner.run(frame, detect)
        frame += 1
        self.assertEqual(runner.run(frame, detect)[1], 0)  # delta exactly 1.0 -> static
        frame += 1
        _, inferred = runner.run(frame, detect)
        self.assertEqual((len(calls), inferred), (2, 1))  # delta 2.0 -> rerun

    def test_overlapping_duplicates_stitch_to_one_full_box(self):
        frame = self.frame()
        frame[20:60, 60:100] = 255  # object spans three tiles, fully seen by tile (48, 0)
        runner = TileRunner(plan(128, 128, 64, 16), key_interval=1, threshold=0.0, iou=0.5)
        stitched, inferred = runner.run(frame, bright_box_detector())
        self.assertEqual((stitched, inferred), ([(60, 20, 100, 60, 0.9, 0)], 9))

    def test_crop_coordinates_map_to_source(self):
        frame = self.frame(112, 64)
        frame[10:30, 58:78] = 255
        runner = TileRunner([(48, 0, 112, 64)], key_interval=1, threshold=0.0, iou=0.5)
        stitched, _ = runner.run(frame, bright_box_detector())
        self.assertEqual(stitched, [(58, 10, 78, 30, 0.9, 0)])

    def test_detections_clipped_to_tile(self):
        runner = TileRunner([(0, 0, 64, 64)], key_interval=1, threshold=0.0, iou=0.5)
        stitched, _ = runner.run(self.frame(64, 64), lambda crop: [(-5, -5, 700, 700, 0.9, 0)])
        self.assertEqual(stitched, [(0, 0, 64, 64, 0.9, 0)])

    def test_fractional_coordinates_not_rounded(self):
        runner = TileRunner([(0, 0, 64, 64)], key_interval=1, threshold=0.0, iou=0.5)
        stitched, _ = runner.run(self.frame(64, 64), lambda crop: [(1.2, 3.4, 10.8, 20.6, 0.9, 0)])
        self.assertEqual(stitched, [(1.2, 3.4, 10.8, 20.6, 0.9, 0)])

    def test_invalid_detections_rejected(self):
        bad_outputs = [
            [(1, 1, 10, 10, 0.9)],                      # wrong arity
            [(1, 1, 10, 10, "0.9", 0)],                 # non-numeric score
            [(1, 1, 10, 10, float("nan"), 0)],          # NaN
            [(5, 5, 10, 5, 0.9, 0)],                    # empty box
            [(1, 1, 10, 10, 0.9, 0.5)],                 # fractional class id
            ["junk"],
            None,
        ]
        runner = TileRunner([(0, 0, 64, 64)], key_interval=1, threshold=0.0, iou=0.5)
        frame = self.frame(64, 64)
        for output in bad_outputs:
            with self.assertRaises(ValueError):
                runner.run(frame, lambda crop, output=output: output)
        stitched, _ = runner.run(frame, lambda crop: [(1, 1, 10, 10, 0.9, 7)])
        self.assertEqual(stitched, [(1, 1, 10, 10, 0.9, 7)])

    def test_static_textured_tile_skipped(self):
        detect, calls = counting_detector()
        runner = self.grid_runner()
        frame = (np.arange(128 * 128 * 3) % 251).astype(np.uint8).reshape(128, 128, 3)
        runner.run(frame, detect)
        before = len(calls)
        stitched, inferred = runner.run(frame, detect)
        self.assertEqual((stitched, len(calls) - before, inferred), ([], 0, 0))

    def test_changed_flat_tile_reruns(self):
        detect, calls = counting_detector()
        runner = self.grid_runner()
        frame = self.frame()
        frame[:] = 100
        runner.run(frame, detect)
        before = len(calls)
        frame[:] = 130  # uniform flat level change across every tile
        stitched, inferred = runner.run(frame, detect)
        self.assertEqual((stitched, len(calls) - before, inferred), ([], 9, 9))

    def test_complementary_seam_partials_both_kept(self):
        frame = self.frame(96, 64)
        frame[10:50, 10:86] = 255  # split across seam, no tile sees it whole
        runner = TileRunner([(0, 0, 64, 64), (48, 0, 96, 64)], key_interval=1, threshold=0.0, iou=0.5)
        stitched, inferred = runner.run(frame, bright_box_detector())
        self.assertEqual((sorted(d[:4] for d in stitched), inferred), ([(10, 10, 64, 50), (48, 10, 86, 50)], 2))

    def test_cache_refreshes_after_change(self):
        outputs = [[(10, 10, 30, 30, 0.9, 0)], [(12, 10, 30, 30, 0.8, 0)]]
        calls = []

        def detect(crop):
            calls.append(1)
            return list(outputs[min(len(calls) - 1, 1)])

        runner = TileRunner([(0, 0, 64, 64)], key_interval=4, threshold=0.0, iou=0.5)
        frame = self.frame(64, 64)
        self.assertEqual(runner.run(frame, detect), ([(10, 10, 30, 30, 0.9, 0)], 1))
        frame[:] += 5
        self.assertEqual(runner.run(frame, detect), ([(12, 10, 30, 30, 0.8, 0)], 1))
        self.assertEqual(runner.run(frame, detect), ([(12, 10, 30, 30, 0.8, 0)], 0))  # cached
        self.assertEqual(len(calls), 2)

    def test_decode_reapplied_on_cache_hits(self):
        detect_calls, decode_seen = [], []

        def detect(crop):
            detect_calls.append(1)
            return np.array([[10.0, 10.0, 30.0, 30.0, 0.9, 0]])  # opaque features

        def decode(features):
            decode_seen.append(features)
            x1, y1, x2, y2, score, cls = features[0]
            return [(int(x1), int(y1), int(x2), int(y2), float(score), int(cls))]

        runner = TileRunner([(0, 0, 64, 64)], key_interval=4, threshold=0.0, iou=0.5)
        frame = self.frame(64, 64)
        inferred_counts = []
        for _ in range(3):
            stitched, inferred = runner.run(frame, detect, decode)  # decode positional
            self.assertEqual(stitched, [(10, 10, 30, 30, 0.9, 0)])
            inferred_counts.append(inferred)
        self.assertEqual(inferred_counts, [1, 0, 0])
        self.assertEqual((len(detect_calls), len(decode_seen)), (1, 3))  # detect once, decode always
        self.assertTrue(all(f is decode_seen[0] for f in decode_seen))  # cached features reused

    def test_decode_invalid_output_rejected(self):
        runner = TileRunner([(0, 0, 64, 64)], key_interval=1, threshold=0.0, iou=0.5)
        decode = lambda feats: [(1, 1, 10, 10, float("nan"), 0), (1, 1, 10, 10, 0.9, 0)]  # noqa: E731
        with self.assertRaises(ValueError):
            runner.run(self.frame(64, 64), lambda crop: None, decode)

    def test_decode_failure_propagates(self):
        runner = TileRunner([(0, 0, 64, 64)], key_interval=4, threshold=0.0, iou=0.5)
        frame = self.frame(64, 64)
        decode_calls = []

        def decode(features):
            decode_calls.append(1)
            if len(decode_calls) > 1:
                raise RuntimeError("down")
            return []

        runner.run(frame, lambda crop: [], decode)  # keyframe: features cached
        with self.assertRaises(RuntimeError):
            runner.run(frame, lambda crop: [], decode)  # cache hit re-applies decode

    def test_rejects_bad_frames_detect_and_args(self):
        runner = TileRunner([(0, 0, 64, 64)], key_interval=1, threshold=0.0, iou=0.5)
        with self.assertRaises(ValueError):
            runner.run(np.zeros((64, 64), dtype=np.uint8), lambda c: [])
        with self.assertRaises(ValueError):
            runner.run(np.zeros((64, 64, 4), dtype=np.uint8), lambda c: [])
        with self.assertRaises(ValueError):
            runner.run(np.zeros((64, 64, 3), dtype=np.float32), lambda c: [])
        with self.assertRaises(ValueError):
            runner.run(np.zeros((32, 32, 3), dtype=np.uint8), lambda c: [])
        with self.assertRaises(TypeError):
            runner.run(self.frame(64, 64), 42)
        with self.assertRaises(TypeError):
            runner.run(self.frame(64, 64), lambda c: [], decode="nope")
        with self.assertRaises(ValueError):
            TileRunner([], key_interval=1, threshold=0.0, iou=0.5)
        with self.assertRaises(TypeError):
            TileRunner([(0, 0, 64.0, 64)], key_interval=1, threshold=0.0, iou=0.5)
        base = dict(key_interval=1, threshold=0.0, iou=0.5)
        for key, value in [("key_interval", 0), ("threshold", -1.0), ("iou", 1.5)]:
            with self.assertRaises(ValueError):
                TileRunner([(0, 0, 64, 64)], **{**base, key: value})


class QualityTests(unittest.TestCase):
    def test_perfect_predictions(self):
        result = quality([[(0, 0, 40, 40, 0.9, 0)]], [[(0, 0, 40, 40, 1, 0)]])
        self.assertEqual((result["map50"], result["map50_95"]), (1.0, 1.0))
        self.assertIsNone(result["small_recall50"])

    def test_miss_lowers_ap(self):
        truth = [[(0, 0, 40, 40, 1, 0), (50, 0, 90, 40, 1, 0)]]
        result = quality([[(0, 0, 40, 40, 0.9, 0)]], truth)
        self.assertAlmostEqual(result["map50"], 51 / 101)
        self.assertAlmostEqual(result["map50_95"], 51 / 101)
        self.assertIsNone(result["small_recall50"])

    def test_false_positive_penalizes_precision(self):
        truth = [[(0, 0, 40, 40, 1, 0)]]
        preds = [[(200, 200, 240, 240, 0.95, 0), (0, 0, 40, 40, 0.9, 0)]]
        self.assertAlmostEqual(quality(preds, truth)["map50"], 0.5)

    def test_iou_threshold_grid(self):
        preds = [[(0, 0, 40, 20, 0.9, 0)]]  # IoU exactly 0.5
        truth = [[(0, 0, 40, 40, 1, 0)]]
        result = quality(preds, truth)
        self.assertEqual(result["map50"], 1.0)
        self.assertAlmostEqual(result["map50_95"], 0.1)

    def test_small_recall(self):
        small = (0, 0, 20, 20, 1, 0)
        self.assertAlmostEqual(quality([[(0, 0, 20, 20, 0.8, 0)]], [[small]])["small_recall50"], 1.0)
        result = quality([[]], [[small]])
        self.assertEqual((result["small_recall50"], result["map50"]), (0.0, 0.0))
        self.assertIsNone(quality([[(0, 0, 40, 40, 0.8, 0)]], [[(0, 0, 40, 40, 1, 0)]])["small_recall50"])
        # exactly 32x32 is not small
        result = quality([[(0, 0, 32, 32, 0.8, 0)]], [[(0, 0, 32, 32, 1, 0)]])
        self.assertIsNone(result["small_recall50"])

    def test_no_cross_frame_matching(self):
        truth = [[(0, 0, 40, 40, 1, 0)], []]
        preds = [[], [(0, 0, 40, 40, 0.9, 0)]]
        self.assertEqual(quality(preds, truth)["map50"], 0.0)

    def test_multiclass_average(self):
        truth = [[(0, 0, 40, 40, 1, 0), (50, 0, 90, 40, 1, 1)]]
        preds = [[(0, 0, 40, 40, 0.9, 0)]]
        self.assertAlmostEqual(quality(preds, truth)["map50"], 0.5)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            quality([[], [], []], [[]])
        with self.assertRaises(ValueError):
            quality([[(0, 0, 40, 40, 0.9)]], [[(0, 0, 40, 40, 1, 0)]])
        with self.assertRaises(ValueError):
            quality([[]], [[(0, 0, 40, 40, 1, "a")]])
        with self.assertRaises(ValueError):
            quality([[]], [[(0, 0, float("inf"), 40, 1, 0)]])

    def test_json_types_and_determinism(self):
        truth = [[(0, 0, 40, 40, 1, 0), (0, 0, 20, 20, 1, 1)], [(50, 50, 90, 90, 1, 0)]]
        preds = [
            [(0, 0, 40, 40, 0.9, 0), (0, 0, 20, 20, 0.8, 1), (300, 300, 340, 340, 0.7, 0)],
            [(50, 50, 90, 90, 0.6, 0)],
        ]
        result = quality(preds, truth)
        self.assertEqual(result, quality(preds, truth))
        self.assertIsInstance(result["map50"], float)
        self.assertIsInstance(result["map50_95"], float)
        self.assertIsInstance(result["small_recall50"], float)
        self.assertEqual(json.loads(json.dumps(result)), result)


if __name__ == "__main__":
    unittest.main()
