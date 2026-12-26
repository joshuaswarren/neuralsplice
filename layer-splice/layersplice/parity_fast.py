"""Vectorized parity gate: same verdicts as planner.parity_ok, ~50x faster.

`planner.parity_ok` is the per-engine acceptance gate the split-plan CLI
runs over every activation buffer (cli.py:104).  Its math is three
full-Python passes over the decoded activation list -- finiteness scan,
norms+dot, and the ULP walk -- each element paying a struct round-trip.
For an N-token, 4096-wide fp32 buffer that is ~12N pure-Python float ops
plus 2N struct calls; at 240K tokens that is seconds of interpreter time
per engine per layer, on the planner's critical path before any GPU
work can be accepted.

`parity_ok_fast` computes the identical verdict with four vectorized
numpy passes:

* finiteness: ``np.isfinite(raw_view).all()`` -- one pass, no decode,
  rejecting the same non-finite inputs (the raw fp16/bf16 bit patterns
  whose fp32 decode is non-finite are exactly the IEEE non-finite
  encodings).
* cosine: f32/bf16/fp16 all decode to float32 arrays (bf16 via the
  same zero-pad shift the scalar path uses, fp16 via float32 view of
  the struct 'e' domain), then ``dot/(||a|| ||b||)`` -- one fused
  reduction.
* ULP (fp32 only): the scalar trick -- map each float to its ordered
  integer (negative: mask-and-invert, non-negative: sign bit set) --
  as two vectorized int32 views and one subtraction.  MAX_ULP and the
  norm-tolerance math are imported from planner, so the thresholds
  cannot drift.

The verdict contract (same booleans for same inputs, including the
NaN-never-passes rule `NaN >= t` is False) is pinned by an oracle test
against planner.parity_ok over randomized buffers across all three
dtypes.
"""

from __future__ import annotations

import numpy as np

from .planner import COS_TOL, MAX_ULP

_DTYPE_NP = {1: np.float16, 2: None, 3: np.float32}


def decode_f32_np(raw: memoryview, dtype: int) -> np.ndarray:
    """Decode activation bytes to a float32 array (scalar-path parity)."""
    buf = np.frombuffer(raw, dtype=np.uint8)
    if dtype == 3:
        return buf.view(np.float32).astype(np.float32)
    if dtype == 1:  # fp16
        return buf.view(np.float16).astype(np.float32)
    if dtype == 2:  # bf16: zero-pad low 16 bits into fp32
        halves = buf.view(np.uint16).astype(np.uint32)
        return (halves << 16).view(np.float32)
    raise ValueError(f"unknown dtype code {dtype}")


def _ordered_ints(f32: np.ndarray) -> np.ndarray:
    """Map float32 to its ordered-integer form (the scalar ULP trick)."""
    xi = f32.view(np.int32)
    return np.where(xi < 0, ~xi & 0x7FFFFFFF, xi | np.int32(-0x80000000))


def parity_ok_fast(reference: memoryview, got: memoryview, dtype: int) -> bool:
    """Vectorized planner.parity_ok -- same verdicts, vector passes."""
    if len(reference) != len(got):
        return False
    width = {1: 2, 2: 2, 3: 4}[dtype]
    # A buffer whose length is not a whole element count cannot decode;
    # the scalar path raises ValueError on the struct.unpack -- mirror it
    # (a truncated tail is a transport error, not a mismatch verdict).
    if len(reference) % width or len(got) % width:
        raise ValueError(f"activation length {len(reference)}/{len(got)} is not a multiple of {width}")
    ra = np.frombuffer(reference, dtype=np.uint8)
    rb = np.frombuffer(got, dtype=np.uint8)
    # Finiteness on the raw bits: for every supported dtype the decoded
    # value is non-finite iff the raw IEEE encoding is inf/NaN.  bf16 has
    # no numpy dtype, so its check runs on the 16-bit patterns: an inf/NaN
    # bf16 is exactly a pattern whose exponent field is all ones
    # (0x7F80..0x7FFF or 0xFF80..0xFFFF).
    if dtype == 2:
        finite_mask = np.uint16(0x7F80)
        bad = (
            ((ra.view(np.uint16) & finite_mask) == finite_mask)
            | ((rb.view(np.uint16) & finite_mask) == finite_mask)
        )
        if bad.any():
            return False
    elif not (np.isfinite(ra.view(_DTYPE_NP[dtype])).all()
              and np.isfinite(rb.view(_DTYPE_NP[dtype])).all()):
        return False
    va = decode_f32_np(reference, dtype)
    vb = decode_f32_np(got, dtype)
    # The scalar gate sums Python floats (doubles): a float32-accumulated
    # np.dot overflows where the scalar path does not (values near fp32
    # max), so the reductions run in float64 to match the oracle exactly.
    va64 = va.astype(np.float64)
    vb64 = vb.astype(np.float64)
    dot = float(np.dot(va64, vb64))
    na = float(np.sqrt(np.dot(va64, va64)))
    nb = float(np.sqrt(np.dot(vb64, vb64)))
    cos = dot / (na * nb) if na and nb else 0.0
    if not cos >= 1.0 - COS_TOL[dtype]:
        return False
    if dtype == 3:
        return int(np.abs(_ordered_ints(va) - _ordered_ints(vb)).max()) <= MAX_ULP
    return abs(na - nb) <= COS_TOL[dtype] * max(na, nb)
