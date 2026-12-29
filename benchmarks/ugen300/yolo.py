"""YOLOv8 DFL heads, normalized pre-NMS xyxy rows and HailoRT by-class NMS.

Return (x1, y1, x2, y2, score, class_id) in half-open source pixels, highest score first.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

__all__ = ["LetterboxTransform", "letterbox", "decode", "mock_outputs"]

_PAD_GRAY = 114
_RED_R_MIN = 180
_RED_OTHER_MAX = 80
_EPS_COORD = 1e-3


@dataclass(frozen=True, slots=True)
class LetterboxTransform:
    """Scale-and-pad mapping between letterboxed network pixels and source pixels."""

    scale: float
    pad_x: int
    pad_y: int
    src_h: int
    src_w: int
    dst_h: int
    dst_w: int

    def to_source(self, boxes):
        """Map ``(N, 4)`` xyxy boxes from network-input pixels to source pixels."""
        b = np.asarray(boxes, dtype=np.float64)
        if b.ndim != 2 or b.shape[1] != 4:
            raise ValueError("boxes must have shape (N, 4)")
        return (b - (self.pad_x, self.pad_y, self.pad_x, self.pad_y)) / self.scale


@lru_cache(maxsize=16)
def _letterbox_map(src_h, src_w, dst_h, dst_w):
    """Nearest-neighbour index map and padding, cached per frame geometry."""
    scale = min(dst_h / src_h, dst_w / src_w)
    new_h = min(int(round(src_h * scale)), dst_h)
    new_w = min(int(round(src_w * scale)), dst_w)
    pad_x = (dst_w - new_w) // 2
    pad_y = (dst_h - new_h) // 2
    rows = np.clip(np.floor(np.arange(new_h) / scale).astype(np.int64), 0, src_h - 1)
    cols = np.clip(np.floor(np.arange(new_w) / scale).astype(np.int64), 0, src_w - 1)
    return scale, pad_x, pad_y, new_h, new_w, rows, cols


def letterbox(frame, dest):
    """Write RGB pixels directly into the bound HWC buffer with nearest-neighbor sampling."""
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must be an RGB HWC array")
    if frame.dtype != np.uint8:
        raise TypeError("frame must be np.uint8")
    dest = np.asarray(dest)
    if dest.ndim != 3 or dest.shape[2] != 3:
        raise ValueError("dest must be a preallocated RGB HWC array")
    if dest.dtype != np.uint8:
        raise TypeError("dest must be np.uint8")
    src_h, src_w = frame.shape[:2]
    dst_h, dst_w = dest.shape[:2]
    if src_h < 1 or src_w < 1 or dst_h < 1 or dst_w < 1:
        raise ValueError("empty frame or dest")

    scale, pad_x, pad_y, new_h, new_w, rows, cols = _letterbox_map(src_h, src_w, dst_h, dst_w)
    if new_h < dst_h:
        dest[:pad_y] = _PAD_GRAY
        dest[pad_y + new_h:] = _PAD_GRAY
    if new_w < dst_w:
        dest[:, :pad_x] = _PAD_GRAY
        dest[:, pad_x + new_w:] = _PAD_GRAY
    region = dest[pad_y:pad_y + new_h, pad_x:pad_x + new_w]
    if scale == 1.0:
        region[:] = frame
    else:
        for y, source_y in enumerate(rows):
            np.take(frame[source_y], cols, axis=0, out=region[y], mode="clip")
    return LetterboxTransform(scale, pad_x, pad_y, src_h, src_w, dst_h, dst_w)


def decode(outputs, transform, *, fused, confidence=0.25, iou=0.45):
    """Decode ``outputs`` (see module docstring for layouts) into detections.

    ``confidence`` filters detections (inclusive); ``iou`` is the class-aware
    NMS threshold for raw outputs (suppress when IoU with a higher-scoring
    same-class box is strictly greater). Malformed outputs raise
    TypeError/ValueError instead of decoding garbage.
    """
    if not isinstance(outputs, dict):
        raise TypeError("outputs must be a dict of name -> array")
    if not outputs:
        raise ValueError("outputs is empty")
    if not isinstance(transform, LetterboxTransform):
        raise TypeError("transform must be the LetterboxTransform returned by letterbox()")
    confidence = _unit_float(confidence, "confidence")
    iou = _unit_float(iou, "iou")
    if fused:
        return _decode_fused(outputs, transform, confidence)
    return _decode_raw(outputs, transform, confidence, iou)


def mock_outputs(image, fused):
    """Detect one bright red object. Its score is the red fraction of its bounding box."""
    img = np.asarray(image)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("image must be an RGB HWC array")
    if img.dtype != np.uint8:
        raise TypeError("image must be np.uint8")
    h, w = img.shape[:2]
    mask = ((img[..., 0] >= _RED_R_MIN)
            & (img[..., 1] <= _RED_OTHER_MAX)
            & (img[..., 2] <= _RED_OTHER_MAX))
    if not mask.any():
        return {"yolov8n/nms": [np.zeros((0, 5), np.float32)]} if fused \
            else {"output": np.zeros((0, 6), np.float32)}
    ys, xs = np.nonzero(mask)
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    score = np.float32(mask[y1:y2, x1:x2].mean())
    if fused:
        return {"yolov8n/nms": [np.array([[y1 / h, x1 / w, y2 / h, x2 / w, score]],
                                         np.float32)]}
    return {"output": np.array([[x1 / w, y1 / h, x2 / w, y2 / h, score, 0.0]],
                               np.float32)}


def _unit_float(value, name):
    if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a number")
    v = float(value)
    if not math.isfinite(v) or not 0.0 <= v <= 1.0:
        raise ValueError(f"{name} must be within [0, 1], got {value!r}")
    return v


def _as_float_array(value, label):
    arr = np.asarray(value)
    if not np.issubdtype(arr.dtype, np.floating):
        raise TypeError(f"{label} must be a floating-point array, got {arr.dtype}")
    if arr.size and not np.isfinite(arr).all():
        raise ValueError(f"{label} contains NaN or infinite values")
    return arr


def _nms(boxes, scores, classes, iou_thr):
    """Greedy class-aware NMS for raw outputs; keeps indices score-descending."""
    order = np.argsort(-scores, kind="stable")
    x1, y1, x2, y2 = (boxes[:, i] for i in range(4))
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    keep = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        if rest.size == 0:
            break
        inter = (np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
                 * np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None))
        union = areas[i] + areas[rest] - inter
        ious = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        order = rest[(ious <= iou_thr) | (classes[rest] != classes[i])]
    return keep


def _to_tuples(boxes, scores, classes, transform, nms_iou):
    keep = _nms(boxes, scores, classes, nms_iou) if nms_iou is not None \
        else np.argsort(-scores, kind="stable")
    out = []
    max_x, max_y = float(transform.src_w), float(transform.src_h)
    for i in keep:
        x1 = min(max(float(boxes[i, 0]), 0.0), max_x)
        y1 = min(max(float(boxes[i, 1]), 0.0), max_y)
        x2 = min(max(float(boxes[i, 2]), 0.0), max_x)
        y2 = min(max(float(boxes[i, 3]), 0.0), max_y)
        if x2 <= x1 or y2 <= y1:  # collapsed by clipping or degenerate input
            continue
        out.append((x1, y1, x2, y2, float(scores[i]), int(classes[i])))
    return out


def _decode_fused(outputs, transform, confidence):
    values = list(outputs.values())
    if len(values) != 1:
        raise ValueError("fused outputs must contain exactly one NMS entry")
    value = values[0]
    if isinstance(value, np.ndarray):
        if value.ndim == 2:
            per_class = [value]
        elif value.ndim == 3:
            per_class = list(value)
        else:
            raise ValueError("fused NMS array must be (num_classes, N, 5) or (N, 5)")
    elif isinstance(value, (list, tuple)):
        per_class = value
    else:
        raise TypeError("fused NMS output must be a list per class or an ndarray")

    all_boxes, all_scores, all_classes = [], [], []
    for class_id, entry in enumerate(per_class):
        arr = _as_float_array(entry, f"fused NMS entry {class_id}")
        if arr.ndim != 2 or arr.shape[1] != 5:
            raise ValueError(f"fused NMS entries must have shape (N, 5), got {arr.shape}")
        if arr.shape[0] == 0:
            continue
        coords, scores = arr[:, :4], arr[:, 4]
        if coords.min() < -_EPS_COORD or coords.max() > 1.0 + _EPS_COORD:
            raise ValueError("fused NMS coordinates must be normalized to [0, 1]")
        if scores.min() < 0.0 or scores.max() > 1.0:
            raise ValueError("fused NMS scores must be in [0, 1]")
        keep = scores >= confidence
        if not keep.any():
            continue
        norm = np.clip(coords[keep][:, [1, 0, 3, 2]], 0.0, 1.0)
        all_boxes.append(transform.to_source(norm * ((transform.dst_w, transform.dst_h) * 2)))
        all_scores.append(scores[keep])
        all_classes.append(np.full(len(norm), class_id, np.int64))
    if not all_boxes:
        return []
    return _to_tuples(np.concatenate(all_boxes), np.concatenate(all_scores),
                      np.concatenate(all_classes), transform, nms_iou=None)


def _decode_raw(outputs, transform, confidence, iou):
    arrays = [_as_float_array(v, f"output {name!r}") for name, v in outputs.items()]
    if len(arrays) == 1:
        only = arrays[0]
        if only.ndim == 2 and only.shape[1] == 6:
            return _decode_fixture(only, transform, confidence, iou)
        if only.ndim == 3 and only.shape[0] == 1 and only.shape[2] == 6:
            return _decode_fixture(only[0], transform, confidence, iou)

    groups: dict = {}
    for arr in arrays:
        if arr.ndim == 4:
            if arr.shape[0] != 1:
                raise ValueError("raw DFL heads support batch size 1 only")
            arr = arr[0]
        if arr.ndim != 3 or not arr.size:
            raise ValueError("raw heads must be (H, W, C) arrays, or decode a "
                             "single (N, 6) pre-NMS fixture array")
        groups.setdefault((arr.shape[0], arr.shape[1]), []).append(arr)

    all_boxes, all_scores, all_classes = [], [], []
    for (h, w) in sorted(groups, key=lambda k: (-k[0], -k[1])):
        pair = groups[(h, w)]
        if len(pair) == 1:
            raise ValueError(f"head at scale {(h, w)} has no regression/class counterpart")
        if len(pair) > 2:
            raise ValueError(f"got {len(pair)} heads at scale {(h, w)}; expected "
                             "one regression and one class head")
        if transform.dst_h % h or transform.dst_w % w:
            raise ValueError(f"feature map {(h, w)} does not evenly divide the "
                             f"network input {(transform.dst_h, transform.dst_w)}")
        reg, cls = _pick_heads(pair[0], pair[1], (h, w))
        boxes, scores, classes = _decode_scale(reg, cls, transform, confidence)
        if boxes.shape[0]:
            all_boxes.append(boxes)
            all_scores.append(scores)
            all_classes.append(classes)
    if not all_boxes:
        return []
    return _to_tuples(np.concatenate(all_boxes), np.concatenate(all_scores),
                      np.concatenate(all_classes), transform, nms_iou=iou)


def _pick_heads(a, b, scale):
    """Order a regression/class head pair; reject ambiguity instead of guessing."""
    pairs = [(reg, cls) for reg, cls in ((a, b), (b, a))
             if reg.shape[2] >= 16 and reg.shape[2] % 4 == 0 and 0 <= cls.min() <= cls.max() <= 1]
    if len(pairs) != 1:
        raise ValueError(f"invalid or ambiguous DFL/class heads at scale {scale}")
    return pairs[0]


def _dfl_expectation(flat, reg_max):
    """Softmax over each side's bins, then the expected bin value (grid units)."""
    g = flat.reshape(flat.shape[0], 4, reg_max).astype(np.float64)
    g -= g.max(axis=2, keepdims=True)
    np.exp(g, out=g)
    g /= g.sum(axis=2, keepdims=True)
    return g @ np.arange(reg_max, dtype=np.float64)


def _decode_scale(reg, cls, transform, confidence):
    """DFL decode for one scale; boxes mapped to source pixels, may fall outside."""
    h, w, c = reg.shape
    cls_flat = cls.reshape(-1, cls.shape[2])
    sel_anchor, sel_class = np.nonzero(cls_flat >= confidence)
    if sel_anchor.size == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, np.int64)
    dist = _dfl_expectation(reg.reshape(-1, c)[sel_anchor], c // 4)
    stride_x, stride_y = transform.dst_w // w, transform.dst_h // h
    cx = ((sel_anchor % w) + 0.5) * stride_x
    cy = ((sel_anchor // w) + 0.5) * stride_y
    boxes = np.stack([
        cx - dist[:, 0] * stride_x,
        cy - dist[:, 1] * stride_y,
        cx + dist[:, 2] * stride_x,
        cy + dist[:, 3] * stride_y,
    ], axis=1)
    return (transform.to_source(boxes),
            cls_flat[sel_anchor, sel_class].astype(np.float64), sel_class)


def _decode_fixture(arr, transform, confidence, iou):
    if arr.shape[0] == 0:
        return []
    xyxy = arr[:, :4]
    if xyxy.min() < -_EPS_COORD or xyxy.max() > 1.0 + _EPS_COORD:
        raise ValueError("fixture coordinates must be normalized to [0, 1]")
    scores = arr[:, 4]
    if scores.min() < 0.0 or scores.max() > 1.0:
        raise ValueError("fixture scores must be in [0, 1]")
    classes = arr[:, 5]
    if classes.min() < 0.0 or not np.all(classes == np.floor(classes)):
        raise ValueError("fixture classes must be non-negative integers")
    keep = scores >= confidence
    if not keep.any():
        return []
    b = np.clip(xyxy[keep], 0.0, 1.0) * ((transform.dst_w, transform.dst_h) * 2)
    return _to_tuples(transform.to_source(b), scores[keep].astype(np.float64),
                      classes[keep].astype(np.int64), transform, nms_iou=iou)
