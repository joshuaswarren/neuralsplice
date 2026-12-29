"""Unit tests for benchmarks.ugen300.yolo (UGen300 YOLO postprocessing)."""

import unittest

import numpy as np

from benchmarks.ugen300.yolo import LetterboxTransform, decode, letterbox, mock_outputs

GRAY = 114


def _identity(n):
    return letterbox(np.zeros((n, n, 3), np.uint8), np.empty((n, n, 3), np.uint8))


def _one_hot_dfl(h, w, reg_max, spec):
    """DFL head with saturated one-hot bin logits; spec: (row, col) -> (l, t, r, b) bins."""
    arr = np.full((h, w, 4 * reg_max), -1000.0, np.float32)
    for (r, c), bins in spec.items():
        for gi, b in enumerate(bins):
            arr[r, c, gi * reg_max + b] = 1000.0
    return arr


def _cls_head(h, w, nc, spec):
    """Post-sigmoid class head; spec: (row, col) -> {class_id: score}."""
    arr = np.zeros((h, w, nc), np.float32)
    for (r, c), scores in spec.items():
        for cid, s in scores.items():
            arr[r, c, cid] = s
    return arr


def _pattern(h, w):
    vals = np.arange(h)[:, None] * 10 + np.arange(w)[None, :] + 1
    return np.repeat(vals.astype(np.uint8)[..., None], 3, axis=2)


class TestLetterbox(unittest.TestCase):
    def test_pixel_level_cases(self):
        # scale 1 with gray bands
        frame = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
        dest = np.full((6, 6, 3), 7, np.uint8)
        t = letterbox(frame, dest)
        self.assertEqual((t.scale, t.pad_x, t.pad_y), (1.0, 0, 1))
        np.testing.assert_array_equal(dest[1:5], frame)
        np.testing.assert_array_equal(dest[0], GRAY)
        np.testing.assert_array_equal(dest[5], GRAY)

        # downscale 0.5 samples the top-left of each 2x2 block
        dest4 = np.empty((4, 4, 3), np.uint8)
        t = letterbox(_pattern(8, 8), dest4)
        self.assertEqual((t.scale, t.pad_x, t.pad_y), (0.5, 0, 0))
        expected = (np.arange(4)[:, None] * 20 + np.arange(4)[None, :] * 2 + 1).astype(np.uint8)
        np.testing.assert_array_equal(dest4[..., 0], expected)

        # upscale 2x duplicates blocks
        frame2 = np.array([[[1, 1, 1], [2, 2, 2]], [[3, 3, 3], [4, 4, 4]]], np.uint8)
        letterbox(frame2, dest4)
        np.testing.assert_array_equal(
            dest4[..., 0], np.array([[1, 1, 2, 2], [1, 1, 2, 2],
                                     [3, 3, 4, 4], [3, 3, 4, 4]], np.uint8))

    def test_uneven_scale_with_side_pads(self):
        dest = np.empty((6, 6, 3), np.uint8)
        t = letterbox(_pattern(10, 4), dest)  # scale 0.6, pads (2, 0)
        self.assertAlmostEqual(t.scale, 0.6)
        self.assertEqual((t.pad_x, t.pad_y), (2, 0))
        np.testing.assert_array_equal(dest[..., 1], dest[..., 0])
        got = dest[:, :, 0]
        # src rows picked for dest rows 0..5 at scale 0.6: 0,1,3,5,6,8; src cols: 0,1
        np.testing.assert_array_equal(got[:, :2], 114)
        np.testing.assert_array_equal(got[:, 2], [1, 11, 31, 51, 61, 81])
        np.testing.assert_array_equal(got[:, 3], [2, 12, 32, 52, 62, 82])
        np.testing.assert_array_equal(got[:, 4:], 114)

    def test_transform_inverse_mapping(self):
        t = _identity(8)
        self.assertIsInstance(t, LetterboxTransform)
        np.testing.assert_allclose(t.to_source(np.array([[2.0, 3.0, 6.0, 7.0]])),
                                   [[2.0, 3.0, 6.0, 7.0]])
        t2 = letterbox(np.zeros((10, 4, 3), np.uint8), np.empty((6, 6, 3), np.uint8))
        np.testing.assert_allclose(t2.to_source(np.array([[2.0, 1.0, 4.0, 5.0]])),
                                   [[0.0, 1.0 / 0.6, 2.0 / 0.6, 5.0 / 0.6]], atol=1e-12)

    def test_dest_fully_overwritten_and_repeatable(self):
        dest = np.full((6, 6, 3), 200, np.uint8)
        t1 = letterbox(np.full((4, 6, 3), 9, np.uint8), dest)
        first = dest.copy()
        t2 = letterbox(np.full((4, 6, 3), 9, np.uint8), dest)  # cached map reuse
        np.testing.assert_array_equal(first, dest)
        self.assertEqual(t1, t2)
        np.testing.assert_array_equal(dest[0], GRAY)  # prefill garbage gone
        np.testing.assert_array_equal(dest[5], GRAY)
        np.testing.assert_array_equal(dest[1:5], 9)

    def test_rejects_bad_inputs(self):
        dest = np.empty((4, 4, 3), np.uint8)
        with self.assertRaises(TypeError):
            letterbox(np.zeros((4, 4, 3), np.float32), dest)
        with self.assertRaises(ValueError):
            letterbox(np.zeros((4, 4), np.uint8), dest)
        with self.assertRaises(ValueError):
            letterbox(np.zeros((4, 4, 4), np.uint8), dest)
        with self.assertRaises(TypeError):
            letterbox(np.zeros((4, 4, 3), np.uint8), np.empty((4, 4, 3), np.float32))
        with self.assertRaises(ValueError):
            letterbox(np.zeros((0, 4, 3), np.uint8), dest)


class TestDecodeDFL(unittest.TestCase):
    def test_one_hot_bins_exact_box_with_edge_clip_and_batch1(self):
        t = _identity(8)  # 4x4 head over 8x8 input -> stride 2
        spec = {(1, 1): (0, 0, 3, 3)}  # grid distances -> dest box (3, 3, 9, 9)
        reg, cls = _one_hot_dfl(4, 4, 4, spec), _cls_head(4, 4, 1, {(1, 1): {0: 0.75}})
        out = decode({"reg": reg, "cls": cls}, t, fused=False, confidence=0.5, iou=0.45)
        # x2/y2 land past the 8-px source edge and must come out clipped
        self.assertEqual(out, [(3.0, 3.0, 8.0, 8.0, 0.75, 0)])
        out = decode({"reg": reg[None], "cls": cls[None]}, t,
                     fused=False, confidence=0.5, iou=0.45)
        self.assertEqual(out, [(3.0, 3.0, 8.0, 8.0, 0.75, 0)])

    def test_soft_distribution_matches_independent_expectation(self):
        t = _identity(16)
        reg = np.zeros((8, 8, 16), np.float32)  # stride 2 over a 16x16 input
        for gi in range(4):
            reg[4, 4, gi * 4:gi * 4 + 4] = np.array([0.0, 1.0, 2.0, 3.0], np.float32)
        cls = _cls_head(8, 8, 1, {(4, 4): {0: 0.6}})
        out = decode({"reg": reg, "cls": cls}, t, fused=False, confidence=0.5, iou=0.45)
        e = np.exp(np.array([0.0, 1.0, 2.0, 3.0]))
        d = float((np.arange(4) * e).sum() / e.sum())
        cx = 9.0  # (4 + 0.5) * stride 2
        self.assertEqual(len(out), 1)
        np.testing.assert_allclose(out[0], (cx - 2 * d, cx - 2 * d,
                                            cx + 2 * d, cx + 2 * d, 0.6, 0), atol=1e-6)

    def test_padded_dfl_unletterbox_omits_off_frame_box(self):
        src = np.zeros((8, 4, 3), np.uint8)  # H=8, W=4 -> dest 8x8, scale 1, pads (2, 0)
        t = letterbox(src, np.empty((8, 8, 3), np.uint8))
        reg = _one_hot_dfl(4, 4, 4, {
            (1, 1): (1, 1, 1, 1),  # network box (1,1,5,5) -> source (-1,1,3,5), x1 clipped
            (0, 0): (0, 0, 0, 0),  # network box (1,1,1,1) -> fully inside the pad -> zero area
        })
        cls = _cls_head(4, 4, 1, {(1, 1): {0: 0.75}, (0, 0): {0: 0.9}})
        out = decode({"reg": reg, "cls": cls}, t, fused=False, confidence=0.5, iou=0.45)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0][:4], (0.0, 1.0, 3.0, 5.0))

    def test_multiscale_strides_and_classes(self):
        t = _identity(16)
        out = decode({
            "s8_reg": _one_hot_dfl(16, 16, 4, {(3, 5): (2, 1, 3, 2)}),   # stride 1
            "s8_cls": _cls_head(16, 16, 2, {(3, 5): {1: 0.8}}),
            "s16_reg": _one_hot_dfl(8, 8, 4, {(1, 1): (0, 1, 2, 3)}),    # stride 2
            "s16_cls": _cls_head(8, 8, 2, {(1, 1): {0: 0.95}}),
        }, t, fused=False, confidence=0.5, iou=0.45)
        self.assertEqual(len(out), 2)
        np.testing.assert_allclose(out[0], (3.0, 1.0, 7.0, 9.0, 0.95, 0), atol=1e-6)
        np.testing.assert_allclose(out[1], (3.5, 2.5, 8.5, 5.5, 0.8, 1), atol=1e-6)


class TestDecodeFixture(unittest.TestCase):
    def _fixture(self, rows):
        return {"output": np.array(rows, np.float32).reshape(-1, 6)}

    def test_confidence_filter_and_class_aware_nms(self):
        fx = self._fixture([
            [0.1, 0.1, 0.5, 0.5, 0.9, 0],    # kept
            [0.2, 0.1, 0.6, 0.5, 0.8, 0],    # IoU 0.6 with first, same class -> suppressed
            [0.7, 0.7, 0.95, 0.95, 0.3, 0],  # below confidence
            [0.1, 0.1, 0.5, 0.5, 0.85, 1],   # overlaps first but other class -> kept
        ])
        out = decode(fx, _identity(10), fused=False, confidence=0.5, iou=0.45)
        np.testing.assert_allclose(
            out, [(1.0, 1.0, 5.0, 5.0, 0.9, 0), (1.0, 1.0, 5.0, 5.0, 0.85, 1)], atol=1e-6)

    def test_threshold_boundaries(self):
        t = _identity(10)
        self.assertEqual(len(decode(self._fixture([[0.0, 0.0, 0.1, 0.1, 0.5, 0]]),
                                    t, fused=False, confidence=0.5, iou=0.45)), 1)
        # px A=(0,0,1,2) area 2, B=(0,0,1,4) area 4, inter 2 -> IoU exactly 0.5
        pair = self._fixture([[0.0, 0.0, 0.1, 0.2, 0.9, 0], [0.0, 0.0, 0.1, 0.4, 0.8, 0]])
        self.assertEqual(len(decode(pair, t, fused=False, confidence=0.5, iou=0.5)), 2)
        self.assertEqual(len(decode(pair, t, fused=False, confidence=0.5, iou=0.49)), 1)

    def test_clip_and_output_types(self):
        src = np.zeros((20, 10, 3), np.uint8)  # H=20, W=10 -> dest 10x10: scale .5, pads (2, 0)
        t = letterbox(src, np.empty((10, 10, 3), np.uint8))
        out = decode(self._fixture([[0.0, 0.0, 1.0, 1.0, 0.9, 0]]),
                     t, fused=False, confidence=0.5, iou=0.45)
        # dest (0,0,10,10) -> src (-4,0,16,20) -> clipped to (0,0,10,20)
        self.assertEqual(out[0][:4], (0.0, 0.0, 10.0, 20.0))
        self.assertIsInstance(out[0], tuple)
        self.assertTrue(all(isinstance(v, float) for v in out[0][:5]))
        self.assertIsInstance(out[0][5], int)

    def test_batch1_empty_and_degenerate_fixtures(self):
        t = _identity(10)
        fx = self._fixture([[0.1, 0.1, 0.5, 0.5, 0.9, 0]])["output"][None]
        self.assertEqual(len(decode({"output": fx}, t, fused=False,
                                    confidence=0.5, iou=0.45)), 1)
        self.assertEqual(decode(self._fixture(np.zeros((0, 6))), t,
                                fused=False, confidence=0.5, iou=0.45), [])
        zero_w = self._fixture([[0.2, 0.1, 0.2, 0.5, 0.9, 0]])  # x1 == x2
        self.assertEqual(decode(zero_w, t, fused=False, confidence=0.5, iou=0.45), [])


class TestDecodeFused(unittest.TestCase):
    def test_parity_with_raw_fixture(self):
        """Raw head -> host NMS and the pre-NMS'd native output must agree exactly."""
        t = _identity(10)
        raw = decode({"output": np.array([
            [0.1, 0.1, 0.5, 0.5, 0.9, 0],
            [0.2, 0.1, 0.6, 0.5, 0.8, 0],   # suppressed by host NMS (IoU 0.6)
            [0.7, 0.7, 0.95, 0.95, 0.2, 0],  # below confidence
            [0.1, 0.1, 0.5, 0.5, 0.85, 1],
        ], np.float32)}, t, fused=False, confidence=0.5, iou=0.45)
        # Realistic native NMS output: only survivors, per-class normalized yxyx
        fused = {"yolov8n/nms": [
            np.array([[0.1, 0.1, 0.5, 0.5, 0.9]], np.float32),
            np.array([[0.1, 0.1, 0.5, 0.5, 0.85]], np.float32),
        ]}
        self.assertEqual(decode(fused, t, fused=True, confidence=0.5, iou=0.45), raw)
        self.assertEqual(len(raw), 2)
        np.testing.assert_allclose(raw[0][:4], (1.0, 1.0, 5.0, 5.0))

    def test_entry_forms_and_empty(self):
        t = _identity(10)
        entry = np.array([[0.1, 0.2, 0.5, 0.6, 0.9]], np.float32)  # yxyx
        out2d = decode({"nms": entry}, t, fused=True, confidence=0.5, iou=0.45)
        self.assertEqual(out2d, decode({"nms": entry[None]}, t,
                                       fused=True, confidence=0.5, iou=0.45))
        self.assertEqual(len(out2d), 1)
        empty = decode({"nms": [np.zeros((0, 5), np.float32),
                                np.zeros((0, 5), np.float32)]},
                       t, fused=True, confidence=0.5, iou=0.45)
        self.assertEqual(empty, [])
        zero_h = {"nms": [np.array([[0.1, 0.2, 0.1, 0.6, 0.9]], np.float32)]}  # y1 == y2
        self.assertEqual(decode(zero_h, t, fused=True, confidence=0.5, iou=0.45), [])


class TestMockOutputs(unittest.TestCase):
    def _red_frame(self, h, w, rect, color=(200, 10, 10)):
        img = np.zeros((h, w, 3), np.uint8)
        y1, y2, x1, x2 = rect
        img[y1:y2, x1:x2] = color
        return img

    def _arms(self, dest, t):
        return [decode(mock_outputs(dest, fused=arm), t, fused=arm,
                       confidence=0.5, iou=0.45) for arm in (False, True)]

    def test_detection_matches_pixels_and_arms_agree(self):
        dest = np.empty((32, 32, 3), np.uint8)
        t = letterbox(self._red_frame(32, 32, (10, 20, 8, 24)), dest)
        raw, fused = self._arms(dest, t)
        self.assertEqual(raw, fused)
        self.assertEqual(len(raw), 1)
        self.assertEqual(raw[0][:4], (8.0, 10.0, 24.0, 20.0))
        self.assertGreater(raw[0][4], 0.99)
        self.assertEqual(raw[0][5], 0)

    def test_padded_letterbox_roundtrip_exact(self):
        dest = np.empty((64, 64, 3), np.uint8)
        t = letterbox(self._red_frame(48, 64, (12, 20, 40, 52)), dest)  # scale 1, pad_y 8
        for out in self._arms(dest, t):
            self.assertEqual(out[0][:4], (40.0, 12.0, 52.0, 20.0))

    def test_empty_and_non_red_images(self):
        dest = np.empty((16, 16, 3), np.uint8)
        t = letterbox(np.full((16, 16, 3), GRAY, np.uint8), dest)
        for out in self._arms(dest, t):
            self.assertEqual(out, [])
        img = np.zeros((16, 16, 3), np.uint8)
        img[4:8, 4:8] = (120, 10, 10)    # too dim
        img[10:14, 8:12] = (220, 100, 10)  # too much green
        t = letterbox(img, dest)
        for out in self._arms(dest, t):
            self.assertEqual(out, [])


class TestInvalidInputs(unittest.TestCase):
    """Negative controls: malformed model outputs must be rejected, not decoded."""

    def setUp(self):
        self.t = _identity(8)
        self.raw = lambda arr: decode({"output": arr}, self.t,
                                      fused=False, confidence=0.5, iou=0.45)

    def test_rejects_bad_args_and_transform(self):
        fx = {"output": np.zeros((1, 6), np.float32)}
        with self.assertRaises(TypeError):
            decode([], self.t, fused=False, confidence=0.5, iou=0.45)
        with self.assertRaises(TypeError):
            decode(fx, None, fused=False, confidence=0.5, iou=0.45)
        with self.assertRaises(TypeError):
            decode(fx, [[1, 2, 3, 4]], fused=False, confidence=0.5, iou=0.45)
        for kwargs in ({"confidence": 1.5, "iou": 0.45},
                       {"confidence": 0.5, "iou": -0.1},
                       {"confidence": float("nan"), "iou": 0.45}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                decode(fx, self.t, fused=False, **kwargs)
        with self.assertRaises(ValueError):
            decode({}, self.t, fused=False, confidence=0.5, iou=0.45)
        with self.assertRaises(ValueError):
            decode({}, self.t, fused=True, confidence=0.5, iou=0.45)

    def test_rejects_bad_fixture(self):
        bad = [
            np.zeros((3, 3), np.float32),                                   # wrong columns
            np.array([[0.1, 0.1, 0.5, 0.5, 1.2, 0]], np.float32),           # score > 1
            np.array([[0.1, 0.1, 0.5, 0.5, -0.1, 0]], np.float32),          # score < 0
            np.array([[0.1, 0.1, 0.5, 0.5, 0.9, 1.5]], np.float32),         # fractional class
            np.array([[0.1, 0.1, 0.5, 0.5, 0.9, -1.0]], np.float32),        # negative class
            np.array([[-0.5, 0.1, 0.5, 0.5, 0.9, 0]], np.float32),          # coord out of [0,1]
            np.zeros((2, 3, 6), np.float32),                                # batch > 1
            np.array([[np.nan, 0.1, 0.5, 0.5, 0.9, 0]], np.float32),        # NaN
            np.zeros((3, 3), np.int64),                                     # integer dtype
        ]
        for arr in bad:
            with self.subTest(shape=arr.shape, dtype=arr.dtype), \
                    self.assertRaises((ValueError, TypeError)):
                self.raw(arr)

    def test_rejects_bad_dfl_heads(self):
        zeros16 = np.zeros((4, 4, 16), np.float32)
        nan = zeros16.copy()
        nan[0, 0, 0] = np.nan
        cases = [
            ({"reg": np.zeros((4, 4, 16), np.int64),
              "cls": np.zeros((4, 4, 1), np.int64)}, TypeError),
            ({"reg": nan, "cls": np.zeros((4, 4, 1), np.float32)}, ValueError),
            ({"reg": np.full_like(zeros16, 2), "cls": np.full((4, 4, 1), 1.5, np.float32)}, ValueError),
            ({"reg": zeros16}, ValueError),                                 # lone head
            ({"a": zeros16, "b": zeros16, "c": np.zeros((4, 4, 1), np.float32)},
             ValueError),                                                   # 3 heads
            ({"a": np.full((4, 4, 16), 2.0, np.float32),
              "b": np.full((4, 4, 16), 2.0, np.float32)}, ValueError),      # ambiguous
            ({"reg": np.zeros((2, 4, 4, 16), np.float32),
              "cls": np.zeros((2, 4, 4, 1), np.float32)}, ValueError),      # batch > 1
            ({"reg": np.zeros((4, 4, 14), np.float32),
              "cls": np.zeros((4, 4, 1), np.float32)}, ValueError),         # not 4*reg_max
            ({"reg": np.zeros((3, 3, 16), np.float32),
              "cls": np.zeros((3, 3, 1), np.float32)}, ValueError),         # uneven stride
            ({"a": np.zeros((3, 3), np.float32)}, ValueError),              # not (H, W, C)
        ]
        for outputs, exc in cases:
            label = sorted(outputs) if isinstance(outputs, dict) else "single"
            with self.subTest(names=label), self.assertRaises(exc):
                decode(outputs, self.t, fused=False, confidence=0.5, iou=0.45)

    def test_rejects_bad_fused(self):
        z = np.zeros((0, 5), np.float32)
        cases = [
            ({"a": [z], "b": [z]}, ValueError),                     # two entries
            ({"nms": "nms"}, TypeError),                            # not a list/array
            ({"nms": [np.zeros((1, 4), np.float32)]}, ValueError),  # wrong columns
            ({"nms": np.zeros(5, np.float32)}, ValueError),         # 1-D
            ({"nms": [np.array([[0.1, 0.2, 0.5, 0.6, 1.5]], np.float32)]}, ValueError),
            ({"nms": [np.array([[-0.2, 0.2, 0.5, 0.6, 0.9]], np.float32)]}, ValueError),
            ({"nms": np.array([[np.nan, 0.2, 0.5, 0.6, 0.9]], np.float32)}, ValueError),
        ]
        for outputs, exc in cases:
            with self.subTest(exc=exc.__name__), self.assertRaises(exc):
                decode(outputs, self.t, fused=True, confidence=0.5, iou=0.45)


if __name__ == "__main__":
    unittest.main()
