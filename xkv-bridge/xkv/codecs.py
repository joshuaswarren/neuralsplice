"""Element and block codecs for KV tensors.

Every codec works on the last axis (the head dimension). Decoders return
float32, which holds every value of every supported encoding exactly.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from xkv.desc import INT8_PER_TOKEN_HEAD, token_head_bytes

# Values per pass of the encode/quantize/dequantize loops. A long context holds
# hundreds of millions of values per layer; working a pass at a time keeps the
# float temporaries at a few hundred KiB (cache resident) instead of several
# copies of the whole tensor.
CHUNK_VALUES = 1 << 16

# ---------------------------------------------------------------- bfloat16


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """Round float32 to bfloat16 (nearest, ties to even); returns uint16 bits."""
    x_arr = np.asarray(x, dtype=np.float32)
    if x_arr.size == 0:
        return np.empty(x_arr.shape, dtype=np.uint16)
    bits = np.ascontiguousarray(x_arr).reshape(-1).view(np.uint32)
    n = len(bits)
    out = np.empty(n, dtype=np.uint16)
    chunk = min(n, CHUNK_VALUES)
    scratch = np.empty(chunk, dtype=np.uint32)
    nan_buf = np.empty(chunk, dtype=np.bool_)
    for i in range(0, n, chunk):
        b = bits[i : i + chunk]
        m = len(b)
        s = scratch[:m]
        nan = nan_buf[:m]
        # IEEE-754 float32 NaN: exponent == 0xFF and mantissa != 0
        np.bitwise_and(b, np.uint32(0x7FFFFFFF), out=s)
        np.greater(s, np.uint32(0x7F800000), out=nan)
        np.right_shift(b, np.uint32(16), out=s)
        s &= np.uint32(1)
        s += np.uint32(0x7FFF)
        with np.errstate(over="ignore"):
            s += b
        s >>= np.uint32(16)
        out_chunk = out[i : i + m]
        np.copyto(out_chunk, s, casting="unsafe")
        if nan.any():
            out_chunk[nan] = np.uint16(0x7FC0)
    return out.reshape(x_arr.shape)


def bf16_bits_to_f32(b: np.ndarray) -> np.ndarray:
    src = np.asarray(b, dtype=np.uint16)
    out_u32 = np.empty(src.shape, dtype=np.uint32)
    if src.size:
        flat_src = np.ascontiguousarray(src).reshape(-1)
        flat_dst = out_u32.reshape(-1)
        for i in range(0, len(flat_src), CHUNK_VALUES):
            chunk = flat_dst[i : i + CHUNK_VALUES]
            np.copyto(chunk, flat_src[i : i + CHUNK_VALUES], casting="safe")
            chunk <<= np.uint32(16)
    return out_u32.view(np.float32)


def _round_bf16_inplace(dst_f32: np.ndarray, scratch_u32: np.ndarray, nan_buf: np.ndarray) -> None:
    """Round a contiguous float32 buffer in place to bfloat16 precision (ties to even)."""
    b = dst_f32.reshape(-1).view(np.uint32)
    m = len(b)
    s = scratch_u32[:m]
    nan = nan_buf[:m]
    np.bitwise_and(b, np.uint32(0x7FFFFFFF), out=s)
    np.greater(s, np.uint32(0x7F800000), out=nan)
    np.right_shift(b, np.uint32(16), out=s)
    s &= np.uint32(1)
    s += np.uint32(0x7FFF)
    with np.errstate(over="ignore"):
        b += s
    b &= np.uint32(0xFFFF0000)
    if nan.any():
        b[nan] = np.uint32(0x7FC00000)


# ------------------------------------------------------- float8 e4m3fn
# OCP FP8 E4M3 ("fn": finite, no infinities). Bias 7, max 448,
# NaN = S.1111.111, subnormals m * 2**-9.


def _e4m3_table() -> np.ndarray:
    t = np.empty(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if code & 0x80 else 1.0
        e = (code >> 3) & 0xF
        m = code & 0x7
        if e == 0xF and m == 0x7:
            t[code] = np.nan
        elif e == 0:
            t[code] = sign * m * 2.0**-9
        else:
            t[code] = sign * (1.0 + m / 8.0) * 2.0 ** (e - 7)
    return t


E4M3_TABLE = _e4m3_table()
# Non-negative finite codes in increasing value order (0x00..0x7E).
_E4M3_POS = E4M3_TABLE[:0x7F]


def f8e4m3_decode(codes: np.ndarray) -> np.ndarray:
    return E4M3_TABLE[np.asarray(codes, dtype=np.uint8)]


def _e4m3_nearest(x: np.ndarray) -> np.ndarray:
    """The rounding rule of f8e4m3_encode, by search over the 127 finite magnitudes.

    Slow (a binary search per value); it builds the table f8e4m3_encode reads.
    """
    x = np.asarray(x, dtype=np.float32)
    mag = np.minimum(np.abs(x), np.float32(448.0))  # saturate; keeps NaN
    hi = np.clip(np.searchsorted(_E4M3_POS, mag, side="left"), 0, 0x7E)
    lo = np.clip(hi - 1, 0, 0x7E)
    with np.errstate(invalid="ignore"):  # signaling NaNs; coded below
        d_hi = np.abs(_E4M3_POS[hi] - mag)
        d_lo = np.abs(mag - _E4M3_POS[lo])
    pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((hi & 1) == 0))
    code = np.where(pick_hi, hi, lo).astype(np.uint8)
    code[np.isnan(x)] = 0x7F
    return code | (np.signbit(x).astype(np.uint8) << 7)


# Code for each float32 whose low 16 bits are zero, indexed by its high 16 bits.
_E4M3_FROM_HIGH16 = _e4m3_nearest((np.arange(1 << 16, dtype=np.uint32) << 16).view(np.float32))


def f8e4m3_encode(x: np.ndarray) -> np.ndarray:
    """float32 -> e4m3fn codes, nearest with ties to even mantissa.

    Finite magnitudes above 448 saturate to +-448 and NaN stays NaN, as in
    vLLM's cache writes (__NV_SATFINITE, csrc/quantization/w8a8/fp8/nvidia/
    quant_utils.cuh:226, 270 at 716091df). A plain torch cast gives NaN instead.

    One table read per value. The high half of a float32 keeps 7 mantissa bits
    and e4m3 needs 3, so the low half matters only by being zero or not (exact
    tie or above it). ORing that into bit 16 (round to odd) loses nothing: every
    e4m3 value and every midpoint between two has bit 16 clear.
    """
    x = np.asarray(x, dtype=np.float32)
    bits = np.ascontiguousarray(x).reshape(-1).view(np.uint32)
    out = np.empty(bits.shape, np.uint8)
    for i in range(0, len(bits), CHUNK_VALUES):
        b = bits[i : i + CHUNK_VALUES]
        idx = b & np.uint32(0xFFFF)
        idx += np.uint32(0xFFFF)  # carries into bit 16 unless the low half is zero
        idx |= b
        idx >>= 16
        # idx < 65536 always; "clip" only lets take() write to out unbuffered.
        _E4M3_FROM_HIGH16.take(idx, out=out[i : i + CHUNK_VALUES], mode="clip")
    return out.reshape(x.shape)


# ------------------------------------------------------------- GGML Q8_0
# block_q8_0 { ggml_half d; int8_t qs[32]; }  -> 34 bytes per 32 values.
QK8_0 = 32
Q8_0_BLOCK = np.dtype([("d", "<f2"), ("qs", "i1", (QK8_0,))])
Q8_0_BLOCK_BYTES = Q8_0_BLOCK.itemsize


def _roundf(v: np.ndarray) -> np.ndarray:
    """C roundf (half away from zero) on float32.

    floor(|v| + 0.5) is not that: the float32 sum itself rounds, so the largest
    value below 0.5 came out as 1. |v| - floor(|v|) is exact.
    """
    a = np.abs(v)
    r = np.floor(a)
    a -= r
    r += a >= 0.5
    return np.copysign(r, v, out=r)


def q8_0_quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ggml quantize_row_q8_0_ref: returns (d float16 [..., nb], qs int8 [..., nb, 32])."""
    x = np.asarray(x, dtype=np.float32)
    assert x.shape[-1] % QK8_0 == 0, "Q8_0 needs the last axis to be a multiple of 32"
    lead = (*x.shape[:-1], x.shape[-1] // QK8_0)
    d = np.empty(lead, np.float16)
    qs = np.empty((*lead, QK8_0), np.int8)
    if x.size == 0:
        return d, qs
    blocks, flat_d, flat_qs = x.reshape(-1, QK8_0), d.reshape(-1), qs.reshape(-1, QK8_0)
    n_blocks = len(blocks)
    step = max(1, CHUNK_VALUES // QK8_0)
    chunk_blocks = min(n_blocks, step)
    buf_a = np.empty((chunk_blocks, QK8_0), dtype=np.float32)
    buf_r = np.empty((chunk_blocks, QK8_0), dtype=np.float32)
    buf_ge = np.empty((chunk_blocks, QK8_0), dtype=np.bool_)
    buf_dd = np.empty(chunk_blocks, dtype=np.float32)
    buf_idv = np.empty(chunk_blocks, dtype=np.float32)
    inv_127 = np.float32(127.0)
    one = np.float32(1.0)
    half = np.float32(0.5)
    zero = np.float32(0.0)
    for i in range(0, n_blocks, step):
        end = min(i + step, n_blocks)
        m = end - i
        v = blocks[i:end]
        a = buf_a[:m]
        r = buf_r[:m]
        ge = buf_ge[:m]
        dd = buf_dd[:m]
        idv = buf_idv[:m]
        np.abs(v, out=a)
        np.max(a, axis=-1, out=dd)
        dd /= inv_127
        flat_d[i:end] = dd
        idv.fill(zero)
        with np.errstate(divide="ignore"):
            np.divide(one, dd, out=idv, where=dd != zero)
        # Since idv >= 0, |v * idv| == |v| * idv bit-for-bit in IEEE-754.
        a *= idv[:, None]
        np.floor(a, out=r)
        a -= r
        np.greater_equal(a, half, out=ge)
        r += ge
        np.copysign(r, v, out=r)
        np.copyto(flat_qs[i:end], r, casting="unsafe")
    return d, qs


def _q8_0_flattenable(d: np.ndarray, qs: np.ndarray) -> bool:
    # Adjacent block axes must coalesce in both fields. Testing via a
    # reshape or .shape assignment can allocate a full discarded copy.
    axes = [(n, ds, s) for n, ds, s in zip(d.shape, d.strides, qs.strides[:-1], strict=True) if n > 1]
    return all(ds == n * nds and s == n * ns for (_, ds, s), (n, nds, ns) in pairwise(axes))


def q8_0_dequantize(d: np.ndarray, qs: np.ndarray) -> np.ndarray:
    """ggml dequantize_row_q8_0: y = GGML_FP16_TO_FP32(d) * qs (float32)."""
    d_arr = np.asarray(d, dtype=np.float16)
    qs_arr = np.asarray(qs, dtype=np.int8)
    out = np.empty((*qs_arr.shape[:-2], qs_arr.shape[-2] * QK8_0), dtype=np.float32)
    if out.size == 0:
        return out
    flat_out = out.reshape(-1, QK8_0)
    n_blocks = len(flat_out)
    step = max(1, CHUNK_VALUES // QK8_0)
    if not _q8_0_flattenable(d_arr, qs_arr):
        # A window of packed KV has gaps between heads. Decode a tile of
        # rows at a time without flattening (copying) the input or issuing
        # three NumPy calls for every token. Widen each scale once per block.
        out_blocks = out.reshape(qs_arr.shape)
        rows = qs_arr.shape[-3]
        tile_rows = max(1, step // qs_arr.shape[-2])
        for idx in np.ndindex(qs_arr.shape[:-3]):
            for i in range(0, rows, tile_rows):
                tile = idx + (slice(i, i + tile_rows),)
                scales = d_arr[tile].astype(np.float32)
                np.multiply(qs_arr[tile], scales[..., None], out=out_blocks[tile], dtype=np.float32)
        return out
    flat_qs = qs_arr.reshape(n_blocks, QK8_0)
    flat_d = d_arr.reshape(n_blocks)
    buf_d = np.empty(min(n_blocks, step), dtype=np.float32)
    for i in range(0, n_blocks, step):
        end = min(i + step, n_blocks)
        m = end - i
        dst = flat_out[i:end]
        np.copyto(dst, flat_qs[i:end], casting="safe")
        d_chunk = buf_d[:m]
        np.copyto(d_chunk, flat_d[i:end], casting="safe")
        dst *= d_chunk[:, None]
    return out


def q8_0_pack(d: np.ndarray, qs: np.ndarray) -> bytes:
    nb = int(np.prod(d.shape))
    rec = np.empty(nb, dtype=Q8_0_BLOCK)
    rec["d"] = d.reshape(nb)
    rec["qs"] = qs.reshape(nb, QK8_0)
    return rec.tobytes()


def q8_0_unpack(buf: bytes | memoryview, lead_shape: tuple[int, ...], dim: int):
    nb = int(np.prod(lead_shape)) * (dim // QK8_0)
    rec = np.frombuffer(buf, dtype=Q8_0_BLOCK, count=nb)
    d = rec["d"].reshape(*lead_shape, dim // QK8_0)
    qs = rec["qs"].reshape(*lead_shape, dim // QK8_0, QK8_0)
    return d, qs


def q8_0_records(d: np.ndarray, qs: np.ndarray) -> np.ndarray | None:
    """The packed blocks behind (d, qs) while both are still the whole fields of one
    contiguous array, as a wire receive leaves them. None for anything sliced or copied."""
    rec = d.base
    if not isinstance(rec, np.ndarray) or rec is not qs.base or rec.dtype != Q8_0_BLOCK or not rec.flags.c_contiguous:
        return None
    start = rec.ctypes.data
    same = (d.shape, d.strides, d.ctypes.data) == (rec.shape, rec.strides, start) and (
        qs.shape, qs.strides, qs.ctypes.data) == ((*rec.shape, QK8_0), (*rec.strides, 1), start + 2)
    return rec if same else None


def q8_0_record_span(d: np.ndarray, qs: np.ndarray) -> tuple[np.ndarray, int] | None:
    """(rec, offset) when d/qs are the fields of one contiguous Q8_0_BLOCK array,
    sliced only on the token axis — the layout a wire receive or page pool leaves.
    offset is the first token index into rec. None for split or head-sliced views.

    Unlike q8_0_records this accepts token slices: d = rec["d"][:, a:b] keeps the
    parent's strides, so each head's rec[i, a:b] is still a contiguous span of
    packed blocks that can ride the wire un-copied."""
    rec = d.base
    if (not isinstance(rec, np.ndarray) or rec is not qs.base or rec.dtype != Q8_0_BLOCK
            or not rec.flags.c_contiguous or rec.ndim != 3 or d.ndim != 3 or qs.ndim != 4):
        return None
    h, s, nb = rec.shape
    strides = (s * nb * Q8_0_BLOCK_BYTES, nb * Q8_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES)
    if (d.shape != (h, d.shape[1], nb) or d.strides != strides
            or qs.shape != (h, d.shape[1], nb, QK8_0) or qs.strides != (*strides, 1)
            or qs.ctypes.data - d.ctypes.data != 2):
        return None
    off = d.ctypes.data - rec.ctypes.data
    row = nb * Q8_0_BLOCK_BYTES
    if off < 0 or off % row or off // row + d.shape[1] > s:
        return None
    return rec, off // row


# ---------------------------------------------------------- MLX affine
# mx.quantize(w, group_size, bits) -> (wq uint32, scales, biases)
# w ~= scales * q + biases per group; q packed little-end-first into uint32.


# L1-resident byte LUTs for little-endian 4-bit (2 codes/byte) and 2-bit (4 codes/byte) packing.
_BYTE_VALS = np.arange(256, dtype=np.uint8)
_U8_TO_4BIT_U8 = np.stack((_BYTE_VALS & np.uint8(0x0F), _BYTE_VALS >> np.uint8(4)), axis=-1)
_U8_TO_4BIT_F32 = _U8_TO_4BIT_U8.astype(np.float32)
_U8_TO_2BIT_U8 = np.stack(
    (
        _BYTE_VALS & np.uint8(0x03),
        (_BYTE_VALS >> np.uint8(2)) & np.uint8(0x03),
        (_BYTE_VALS >> np.uint8(4)) & np.uint8(0x03),
        (_BYTE_VALS >> np.uint8(6)) & np.uint8(0x03),
    ),
    axis=-1,
)
_U8_TO_2BIT_F32 = _U8_TO_2BIT_U8.astype(np.float32)


def token_head_quantize(x: np.ndarray, encoding: str) -> np.ndarray:
    """vLLM per-token-head quantizer input, after any engine-specific transform."""
    h, n, d = x.shape
    rows = np.empty((h, n, token_head_bytes(encoding, d)), np.uint8)
    step = max(1, CHUNK_VALUES // max(1, h * d))
    for a in range(0, n, step):
        part = x[:, a:a + step]
        if not np.isfinite(part).all():
            raise ValueError("per-token-head quantization needs finite values")
        dst = rows[:, a:a + step]
        if encoding == INT8_PER_TOKEN_HEAD:
            scale = np.maximum(np.abs(part).max(-1, keepdims=True) / 127, 1e-6)
            q = part * (1 / scale)
            dst[..., :-4].view("i1")[:] = np.clip(q + np.copysign(np.float32(0.5), q), -128, 127)
            dst[..., -4:].view("<f4")[:] = scale
        else:
            lo = np.minimum(part.min(-1, keepdims=True), 0)
            hi = np.maximum(part.max(-1, keepdims=True), 0)
            scale = np.maximum((hi - lo) / 15, 1e-6)
            zp = np.clip(-lo / scale + 0.5, 0, 15).astype(np.uint8)
            q = np.clip(part * (1 / scale) + zp + 0.5, 0, 15).astype(np.uint8)
            dst[..., :-4] = q[..., 0::2] | (q[..., 1::2] << 4)
            dst[..., -4:].view("<f4")[:] = scale
            # vLLM embeds the zero point in the low four mantissa bits.
            dst[..., -4] = (dst[..., -4] & 0xF0) | zp[..., 0]
    return rows


def token_head_dequantize(rows: np.ndarray, encoding: str) -> np.ndarray:
    codes = rows[..., :-4]
    word = np.ascontiguousarray(rows[..., -4:]).view("<u4")
    if encoding == INT8_PER_TOKEN_HEAD:
        return codes.view("i1") * word.view("<f4")
    q = _U8_TO_4BIT_F32[codes].reshape(*codes.shape[:-1], codes.shape[-1] * 2)
    q -= word & 15
    q *= (word & np.uint32(0xFFFFFFF0)).astype("<u4", copy=False).view("<f4")
    return q


def _u8_codes(wq: np.ndarray) -> np.ndarray:
    """8-bit affine codes as a byte view of the words (element 0 is bits 0..7).

    No copy for a little-endian uint32 array whose last axis is contiguous.
    """
    return np.ascontiguousarray(wq, dtype="<u4").view(np.uint8)


def mlx_affine_pack(q: np.ndarray, bits: int) -> np.ndarray:
    if bits == 8:  # the words are the code bytes
        return np.ascontiguousarray(q, dtype=np.uint8).view("<u4").astype(np.uint32, copy=False)
    if bits == 4:
        q8 = np.asarray(q, dtype=np.uint8)
        pairs = q8.reshape(*q8.shape[:-1], q8.shape[-1] // 2, 2)
        packed = np.empty(pairs.shape[:-1], dtype=np.uint8)
        np.left_shift(pairs[..., 1], np.uint8(4), out=packed)
        packed |= pairs[..., 0]
        return np.ascontiguousarray(packed).view("<u4").astype(np.uint32, copy=False)
    if bits == 2:
        q8 = np.asarray(q, dtype=np.uint8)
        quads = q8.reshape(*q8.shape[:-1], q8.shape[-1] // 4, 4)
        packed = np.empty(quads.shape[:-1], dtype=np.uint8)
        np.left_shift(quads[..., 3], np.uint8(6), out=packed)
        packed |= quads[..., 2] << np.uint8(4)
        packed |= quads[..., 1] << np.uint8(2)
        packed |= quads[..., 0]
        return np.ascontiguousarray(packed).view("<u4").astype(np.uint32, copy=False)
    per = 32 // bits
    q = np.asarray(q, dtype=np.uint32)
    q = q.reshape(*q.shape[:-1], q.shape[-1] // per, per)
    shifts = np.arange(per, dtype=np.uint32) * bits
    return np.bitwise_or.reduce(q << shifts, axis=-1).astype(np.uint32)


def mlx_affine_unpack(wq: np.ndarray, bits: int) -> np.ndarray:
    if bits == 8:
        return _u8_codes(wq).astype(np.uint32)
    if bits == 4:
        b = _u8_codes(wq)
        return _U8_TO_4BIT_U8[b].reshape(*b.shape[:-1], b.shape[-1] * 2).astype(np.uint32)
    if bits == 2:
        b = _u8_codes(wq)
        return _U8_TO_2BIT_U8[b].reshape(*b.shape[:-1], b.shape[-1] * 4).astype(np.uint32)
    per = 32 // bits
    shifts = np.arange(per, dtype=np.uint32) * bits
    q = (np.asarray(wq, dtype=np.uint32)[..., None] >> shifts) & np.uint32((1 << bits) - 1)
    return q.reshape(*q.shape[:-2], q.shape[-2] * per)


def scales_to_f32(a: np.ndarray, scale_dtype: str) -> np.ndarray:
    """Stored MLX scales/biases (float32, float16, or bfloat16 bits) as float32."""
    return bf16_bits_to_f32(a) if scale_dtype == "bf16" else np.asarray(a).astype(np.float32)


def round_to(x: np.ndarray, scale_dtype: str) -> np.ndarray:
    if scale_dtype == "f16":
        return x.astype(np.float16).astype(np.float32)
    if scale_dtype == "bf16":
        return bf16_bits_to_f32(f32_to_bf16_bits(x))
    return x.astype(np.float32)


def mlx_affine_dequantize(wq, scales, biases, group_size: int, bits: int, scale_dtype: str) -> np.ndarray:
    """mx.dequantize arithmetic: round(round(s * q) + b), each step rounded to the scale dtype."""
    wq_arr = np.asarray(wq, dtype=np.uint32)
    per = 32 // bits
    dim = wq_arr.shape[-1] * per
    lead = wq_arr.shape[:-1]
    group_shape = (*lead, dim // group_size)
    out = np.empty((*lead, dim), dtype=np.float32)
    if out.size == 0:
        return out

    s = np.broadcast_to(scales_to_f32(scales, scale_dtype), group_shape).reshape(-1, 1)
    b = np.broadcast_to(scales_to_f32(biases, scale_dtype), group_shape).reshape(-1, 1)
    flat_out = out.reshape(-1, group_size)
    n_groups = len(flat_out)
    step = max(1, CHUNK_VALUES // group_size)
    chunk_groups = min(n_groups, step)

    codes_per_byte = 8 // bits if bits in (2, 4, 8) else 0
    if codes_per_byte and group_size % codes_per_byte == 0:
        bytes_per_group = group_size // codes_per_byte
        packed_bytes = _u8_codes(wq_arr).reshape(n_groups, bytes_per_group)
        lut = _U8_TO_4BIT_F32 if bits == 4 else (_U8_TO_2BIT_F32 if bits == 2 else None)
        buf_f16 = np.empty((chunk_groups, group_size), dtype=np.float16) if scale_dtype == "f16" else None
        buf_u32 = np.empty(chunk_groups * group_size, dtype=np.uint32) if scale_dtype == "bf16" else None
        buf_nan = np.empty(chunk_groups * group_size, dtype=np.bool_) if scale_dtype == "bf16" else None
        for i in range(0, n_groups, step):
            end = min(i + step, n_groups)
            m = end - i
            dst = flat_out[i:end]
            pb = packed_bytes[i:end]
            if bits == 8:
                np.copyto(dst, pb, casting="safe")
            else:
                assert lut is not None
                lut.take(pb.reshape(-1), axis=0, out=dst.reshape(-1, codes_per_byte), mode="clip")
            dst *= s[i:end]
            if scale_dtype == "f16":
                assert buf_f16 is not None
                f16_c = buf_f16[:m]
                np.copyto(f16_c, dst, casting="unsafe")
                np.copyto(dst, f16_c, casting="safe")
                dst += b[i:end]
                np.copyto(f16_c, dst, casting="unsafe")
                np.copyto(dst, f16_c, casting="safe")
            elif scale_dtype == "bf16":
                assert buf_u32 is not None and buf_nan is not None
                _round_bf16_inplace(dst, buf_u32, buf_nan)
                dst += b[i:end]
                _round_bf16_inplace(dst, buf_u32, buf_nan)
            else:
                dst += b[i:end]
        return out

    q = mlx_affine_unpack(wq_arr, bits).reshape(n_groups, group_size)
    for i in range(0, n_groups, step):
        c = slice(i, i + step)
        product = round_to(s[c] * q[c].astype(np.float32), scale_dtype)
        flat_out[c] = round_to(product + b[c], scale_dtype)
    return out


def q8_0_to_mlx_affine8(d: np.ndarray, qs: np.ndarray, scale_dtype: str):
    """Q8_0 blocks as MLX affine-8, group 32: q_u = q + 128, s = d, b = -128 d.

    The blocks convert back byte for byte (mlx_affine8_to_q8_0) for f32 and
    f16 scales. Dequantized values equal ggml's d * q only for f32 scales:
    d * q_u needs up to 19 significant bits, which f16 arithmetic rounds.
    """
    if scale_dtype not in ("f32", "f16"):
        raise ValueError("bfloat16 scales would round the float16 Q8_0 scale")
    d32 = np.asarray(d, dtype=np.float16).astype(np.float32)
    bias = -128.0 * d32
    if scale_dtype == "f16" and np.any(np.abs(bias) > 65504.0):
        raise ValueError("Q8_0 scale too large for a float16 MLX bias")
    # q + 128 as a byte is q with its sign bit flipped.
    qu = np.bitwise_xor(np.asarray(qs, np.int8).view(np.uint8), 0x80, order="C")
    qu = qu.reshape(*qu.shape[:-2], qu.shape[-2] * QK8_0)
    np_dt = np.float32 if scale_dtype == "f32" else np.float16
    return mlx_affine_pack(qu, 8), d32.astype(np_dt), bias.astype(np_dt)


def mlx_affine8_to_q8_0(wq, scales, biases, group_size: int, scale_dtype: str):
    """Exact inverse of q8_0_to_mlx_affine8 when every group has b == -128 s
    and s is a float16 value. Otherwise requantizes with ggml's rule; returns
    (d, qs, exact)."""
    s = scales_to_f32(scales, scale_dtype)
    b = scales_to_f32(biases, scale_dtype)
    s16 = s.astype(np.float16)
    exact = bool(np.all(b == -128.0 * s) and np.all(s16.astype(np.float32) == s) and group_size % QK8_0 == 0)
    if exact:
        q = np.bitwise_xor(_u8_codes(wq), 0x80, order="C").view(np.int8)
        q = q.reshape(*q.shape[:-1], q.shape[-1] // QK8_0, QK8_0)
        return np.repeat(s16, group_size // QK8_0, axis=-1), q, True
    d, q = q8_0_quantize(mlx_affine_dequantize(wq, scales, biases, group_size, 8, scale_dtype))
    return d, q, False
