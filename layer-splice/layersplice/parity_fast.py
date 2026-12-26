"""NumPy acceleration for the planner's activation parity gate."""

from __future__ import annotations

import math
import sys

import numpy as np

from .planner import COS_TOL, MAX_ULP, _parity_ok_scalar

_WIDTH = {1: 2, 2: 2, 3: 4}


def _decode(raw: memoryview, dtype: int) -> np.ndarray:
    if dtype == 3:
        return np.frombuffer(raw, dtype="<f4")
    if dtype == 1:
        return np.frombuffer(raw, dtype="<f2")
    halves = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
    return (halves << 16).view(np.float32)


def _ordered_ints(f32: np.ndarray) -> np.ndarray:
    """Signed scalar ULP mapping, widened before arithmetic across zero."""
    xi = f32.view(np.int32).astype(np.int64)
    return np.where(xi < 0, ~xi & 0x7FFFFFFF, xi | -0x80000000)


def parity_ok_fast(reference: memoryview, got: memoryview, dtype: int) -> bool:
    """Use vector reductions for contiguous byte buffers."""
    if len(reference) != len(got):
        return False
    width = _WIDTH.get(dtype)
    if width is None:
        raise ValueError(f"unknown dtype code {dtype}")

    a = memoryview(reference)
    b = memoryview(got)
    if (
        sys.byteorder != "little"
        or a.ndim != 1 or b.ndim != 1
        or a.itemsize != 1 or b.itemsize != 1
        or not a.c_contiguous or not b.c_contiguous
        or len(a) % width
    ):
        # Preserve the scalar buffer and exception semantics.
        return _parity_ok_scalar(reference, got, dtype)

    va = _decode(a, dtype)
    vb = _decode(b, dtype)
    if not (np.isfinite(va).all() and np.isfinite(vb).all()):
        return False
    va64 = va.astype(np.float64)
    vb64 = vb.astype(np.float64)
    na = math.sqrt(float(np.dot(va64, va64)))
    nb = math.sqrt(float(np.dot(vb64, vb64)))
    cos = float(np.dot(va64, vb64)) / (na * nb) if na and nb else 0.0
    tol = COS_TOL[dtype]

    # BLAS and Python sum in different orders. Resolve comparisons near
    # the thresholds with the original reductions. Products of f32 values
    # are exact in f64; by Cauchy-Schwarz the sum of absolute products is
    # bounded by na*nb, giving an O(n*epsilon) absolute cosine error.
    roundoff = 16 * va.size * sys.float_info.epsilon
    if abs(cos - (1.0 - tol)) <= roundoff:
        return _parity_ok_scalar(reference, got, dtype)
    if not cos >= 1.0 - tol:
        return False
    if dtype == 3:
        return int(np.abs(_ordered_ints(va) - _ordered_ints(vb)).max()) <= MAX_ULP

    scale = max(na, nb)
    norm_margin = abs(na - nb) - tol * scale
    if abs(norm_margin) <= roundoff * scale:
        return _parity_ok_scalar(reference, got, dtype)
    return norm_margin <= 0.0
