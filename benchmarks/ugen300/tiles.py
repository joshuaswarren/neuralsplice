"""Source-pixel tile plans, cross-frame reuse, seam suppression and COCO-style scoring."""

from __future__ import annotations

import math

import numpy as np

__all__ = ["plan", "TileRunner", "quality"]

_SMALL_AREA = 32 * 32
_IOU_GRID = tuple((50 + 5 * i) / 100 for i in range(10))


def _is_number(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _is_int(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _starts(size, tile, stride):
    pos = 0
    while True:
        yield pos
        if pos + tile >= size:
            return
        pos += stride


def plan(width, height, tile, overlap):
    """Square-tile bounds covering the image; last tile per axis clipped to the edge."""
    if not (_is_int(width) and _is_int(height) and _is_int(tile) and _is_int(overlap)):
        raise TypeError("plan() expects integer width, height, tile and overlap")
    width, height, tile, overlap = int(width), int(height), int(tile), int(overlap)
    if width <= 0 or height <= 0 or tile <= 0:
        raise ValueError("width, height and tile must be positive")
    if not 0 <= overlap < tile:
        raise ValueError("overlap must satisfy 0 <= overlap < tile")
    stride = tile - overlap
    return [
        (x, y, min(x + tile, width), min(y + tile, height))
        for y in _starts(height, tile, stride)
        for x in _starts(width, tile, stride)
    ]


def _normalize_detections(raw, *, ox, oy, cw, ch, source_w, source_h):
    """Clip crop-pixel detections to the crop and offset to source; reject malformed ones."""
    out = []
    for det in _validated_detections(raw, "tile"):
        x1, y1, x2, y2, score, cls = det
        cx1, cx2 = min(max(x1, 0), cw), min(max(x2, 0), cw)
        cy1, cy2 = min(max(y1, 0), ch), min(max(y2, 0), ch)
        if cx2 <= cx1 or cy2 <= cy1:
            raise ValueError(f"empty detection box: {det!r}")
        seam = (
            (cx1 == 0 and ox > 0)
            or (cy1 == 0 and oy > 0)
            or (cx2 == cw and ox + cw < source_w)
            or (cy2 == ch and oy + ch < source_h)
        )
        out.append((cx1 + ox, cy1 + oy, cx2 + ox, cy2 + oy, score, cls, seam))
    return out


class TileRunner:
    """Run a detector over tiles, skipping static tiles between keyframes."""

    def __init__(self, tiles, *, key_interval, threshold, iou):
        parsed = []
        for bounds in tiles:
            if not isinstance(bounds, (tuple, list)) or len(bounds) != 4:
                raise ValueError(f"tile bounds must be 4-tuples, got {bounds!r}")
            x1, y1, x2, y2 = bounds
            if not (_is_int(x1) and _is_int(y1) and _is_int(x2) and _is_int(y2)):
                raise TypeError(f"tile bounds must be integers, got {bounds!r}")
            if min(x1, y1) < 0 or x2 <= x1 or y2 <= y1:
                raise ValueError(f"tile bounds must be non-empty half-open boxes, got {bounds!r}")
            parsed.append((int(x1), int(y1), int(x2), int(y2)))
        if not parsed:
            raise ValueError("tiles must be non-empty")
        if not _is_int(key_interval) or key_interval < 1:
            raise ValueError("key_interval must be a positive integer")
        if not _is_number(threshold) or not 0 <= threshold <= 255:
            raise ValueError("threshold must lie in [0, 255]")
        if not _is_number(iou) or not 0 < iou <= 1:
            raise ValueError("iou must lie in (0, 1]")
        self.tiles = parsed
        self.key_interval = int(key_interval)
        self.threshold = float(threshold)
        self.iou = float(iou)
        self._size = (max(t[3] for t in parsed), max(t[2] for t in parsed))  # (H, W)
        self._frames = 0
        self._cache: list[tuple[np.ndarray, object] | None] = [None] * len(parsed)

    def run(self, frame, detect, decode=None):
        """Run one frame; return ``(stitched_detections, tiles_inferred)``."""
        if not callable(detect):
            raise TypeError("detect must be callable")
        if decode is not None and not callable(decode):
            raise TypeError("decode must be callable")
        arr = np.asarray(frame)
        if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError("frame must be an RGB uint8 HWC array")
        if arr.shape[:2] != self._size:
            raise ValueError(f"frame shape {arr.shape[:2]} does not match tile plan {self._size}")
        is_key = (self._frames % self.key_interval) == 0
        stitched = []
        inferred = 0
        for index, (x1, y1, x2, y2) in enumerate(self.tiles):
            crop = arr[y1:y2, x1:x2]
            cached = self._cache[index]
            if is_key or cached is None or _mean_abs_delta(cached[0], crop) > self.threshold:
                result = detect(crop)
                inferred += 1
                if self.key_interval > 1:
                    self._cache[index] = (crop.copy(), result)
            else:
                result = cached[1]
            stitched.extend(_normalize_detections(
                result if decode is None else decode(result),
                ox=x1, oy=y1, cw=x2 - x1, ch=y2 - y1, source_w=self._size[1], source_h=self._size[0],
            ))
        self._frames += 1
        return _merge_detections(stitched, self.iou), inferred


def _mean_abs_delta(ref, cur):
    delta = np.subtract(ref, cur, dtype=np.int16)
    return float(np.abs(delta, out=delta).mean())


def _inter_area(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    return float(iw * ih) if iw > 0 and ih > 0 else 0.0


def _box_area(a):
    return float(max(0, a[2] - a[0]) * max(0, a[3] - a[1]))


def _iou(a, b):
    inter = _inter_area(a, b)
    union = _box_area(a) + _box_area(b) - inter
    return inter / union if union > 0 else 0.0


def _merge_detections(records, iou_threshold):
    """Drop seam boxes >= half contained in a non-seam same-class box, then greedy NMS."""
    kept = []
    for rec in records:
        if rec[6] and any(
            (not other[6])
            and other[5] == rec[5]
            and _inter_area(rec[:4], other[:4]) / max(_box_area(rec[:4]), 1e-12) >= 0.5
            for other in records
        ):
            continue
        kept.append(rec)

    def nms_key(rec):
        return (-rec[4], 1 if rec[6] else 0, -_box_area(rec[:4]), rec[0], rec[1], rec[2], rec[3])

    survivors = []
    for rec in sorted(kept, key=nms_key):
        if all(rec[5] != s[5] or _iou(rec[:4], s[:4]) < iou_threshold for s in survivors):
            survivors.append(rec)
    survivors.sort(key=lambda r: (-r[4], r[5], r[0], r[1], r[2], r[3]))
    return [tuple(r[:6]) for r in survivors]


def _validated_detections(frame_dets, kind):
    if frame_dets is None:
        raise ValueError(f"{kind} must be an iterable of detection tuples, not None")
    for det in frame_dets:
        if not isinstance(det, (tuple, list)) or len(det) != 6 or not all(_is_number(v) for v in det):
            raise ValueError(f"malformed {kind} detection: {det!r}")
        if not all(math.isfinite(v) for v in det) or not 0 <= det[4] <= 1 or det[5] < 0 or det[5] != int(det[5]):
            raise ValueError(f"invalid {kind} detection: {det!r}")
        yield (*map(float, det[:5]), int(det[5]))


def _match_class(cls_preds, gt, keys, iou_t):
    """One-to-one score-ordered matching for one class at one threshold."""
    matched = {key: [False] * len(gt[key]) for key in keys}
    tp_fp, pairs = [], []
    for _score, _order, frame_index, cls, box in cls_preds:
        key = (frame_index, cls)
        gts = gt.get(key)
        if gts is None:
            tp_fp.append(0)
            continue
        best, best_iou = -1, 0.0
        for j, g in enumerate(gts):
            if not matched[key][j]:
                v = _iou(box, g[:4])
                if v > best_iou:
                    best_iou, best = v, j
        if best >= 0 and best_iou >= iou_t:
            matched[key][best] = True
            tp_fp.append(1)
            pairs.append((key, best))
        else:
            tp_fp.append(0)
    return tp_fp, pairs


def _ap101(tp_fp, n_gt):
    """Average precision over the COCO 101 recall points."""
    tp = np.cumsum(tp_fp)
    precision = tp / np.arange(1, len(tp) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(tp / n_gt, np.arange(101) / 100)
    return float(np.append(envelope, 0.0)[indices].mean())


def quality(predictions, truth):
    """COCO-style mAP@50, mAP@50:95 and small-object recall for stitched detections."""
    if len(predictions) != len(truth):
        raise ValueError(
            f"frame count mismatch: {len(predictions)} predictions vs {len(truth)} truth frames"
        )
    gt, preds = {}, []
    for frame_index, (pred_frame, truth_frame) in enumerate(zip(predictions, truth)):
        for x1, y1, x2, y2, _score, cls in _validated_detections(truth_frame, "truth"):
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            gt.setdefault((frame_index, cls), []).append((x1, y1, x2, y2, area < _SMALL_AREA))
        for x1, y1, x2, y2, score, cls in _validated_detections(pred_frame, "predictions"):
            preds.append((score, len(preds), frame_index, cls, (x1, y1, x2, y2)))
    classes = sorted({key[1] for key in gt})
    if not classes:
        return {"map50": 0.0, "map50_95": 0.0, "small_recall50": None}
    total_small = sum(1 for dets in gt.values() for box in dets if box[4])
    matched_small, ap50, ap5095 = 0, [], []
    for cls in classes:
        keys = [key for key in gt if key[1] == cls]
        n_gt = sum(len(gt[key]) for key in keys)
        cls_preds = sorted((p for p in preds if p[3] == cls), key=lambda p: (-p[0], p[1]))
        aps = []
        for threshold in _IOU_GRID:
            tp_fp, pairs = _match_class(cls_preds, gt, keys, threshold)
            aps.append(_ap101(tp_fp, n_gt))
            if threshold == _IOU_GRID[0]:
                matched_small += sum(1 for key, j in pairs if gt[key][j][4])
        ap50.append(aps[0])
        ap5095.append(sum(aps) / len(aps))
    small_recall = matched_small / total_small if total_small else None
    return {
        "map50": float(sum(ap50) / len(ap50)),
        "map50_95": float(sum(ap5095) / len(ap5095)),
        "small_recall50": None if small_recall is None else float(small_recall),
    }
