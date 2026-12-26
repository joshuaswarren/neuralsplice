"""Bit-exact parity, bounded-peak-memory, and ABBA benchmark tests for
the L1-LUT and chunked in-place KV codecs in ``xkv.codecs``."""

from __future__ import annotations

import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from xkv import codecs, tensor, wire

TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_codecs  # noqa: E402


def _peak(fn) -> int:
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        fn()
        return max(0, tracemalloc.get_traced_memory()[1] - base)
    finally:
        tracemalloc.stop()


# ---------------------------------------------------------------------------
# 1. BF16 chunked bit-exactness across all special IEEE-754 values & layouts
# ---------------------------------------------------------------------------

def test_bf16_chunked_bit_exact_on_specials_nans_and_multi_chunk(monkeypatch):
    monkeypatch.setattr(codecs, "CHUNK_VALUES", 97)  # non-power-of-two chunk boundary
    rng = np.random.default_rng(10)
    vals = rng.standard_normal((3, 19, 16)).astype(np.float32) * 100.0
    # Inject +/-0, +/-Inf, subnormals, ties, quiet NaN, and signaling NaN bit patterns
    special_u32 = np.array(
        [
            0x00000000,  # +0
            0x80000000,  # -0
            0x7F800000,  # +Inf
            0xFF800000,  # -Inf
            0x7FC00001,  # quiet NaN
            0x7F800001,  # signaling NaN
            0xFFFFFFFF,  # negative NaN (tests uint32 carry wrap)
            0x3F808000,  # exact tie -> even (0x3F80)
            0x3F818000,  # exact tie -> even (0x3F82)
            0x00000001,  # min subnormal
        ],
        dtype=np.uint32,
    ).view(np.float32)
    vals.reshape(-1)[: len(special_u32)] = special_u32

    for arr in (vals, vals.transpose(2, 0, 1), vals[:, ::-2, :]):
        got = codecs.f32_to_bf16_bits(arr)
        want = bench_codecs.ref_f32_to_bf16_bits(arr)
        assert np.array_equal(got, want)
        assert np.array_equal(
            codecs.bf16_bits_to_f32(got).view(np.uint32),
            bench_codecs.ref_bf16_bits_to_f32(want).view(np.uint32),
        )

    # Empty & 0-d scalar
    empty = np.empty((2, 0, 8), dtype=np.float32)
    assert codecs.f32_to_bf16_bits(empty).shape == (2, 0, 8)
    assert codecs.bf16_bits_to_f32(np.empty((2, 0, 8), dtype=np.uint16)).shape == (2, 0, 8)
    s_bits = codecs.f32_to_bf16_bits(np.float32(1.5))
    assert s_bits.shape == () and int(s_bits) == 0x3FC0
    assert float(codecs.bf16_bits_to_f32(s_bits)) == 1.5


# ---------------------------------------------------------------------------
# 2. Q8_0 quantize & dequantize bit-exactness across layouts & chunk sizes
# ---------------------------------------------------------------------------

def test_q8_0_chunked_bit_exact_across_layouts_and_empty(monkeypatch):
    monkeypatch.setattr(codecs, "CHUNK_VALUES", 96)
    rng = np.random.default_rng(11)
    x = (rng.standard_normal((3, 11, 64)) * 20.0).astype(np.float32)
    x[1, 4, :32] = 0.0  # all-zero block
    x[2, 5, :32] = -0.0  # negative-zero block

    for arr in (x, x.transpose(1, 0, 2), x[:, ::-1, :]):
        d, qs = codecs.q8_0_quantize(arr)
        wd, wqs = bench_codecs.ref_q8_0_quantize(arr)
        assert np.array_equal(d, wd) and np.array_equal(qs, wqs)
        assert np.array_equal(codecs.q8_0_dequantize(d, qs), bench_codecs.ref_q8_0_dequantize(wd, wqs))

    # Transposed and reversed dequantize views
    d0, qs0 = codecs.q8_0_quantize(x)
    d_t = d0.transpose(1, 0, 2)
    qs_t = qs0.transpose(1, 0, 2, 3)
    assert np.array_equal(codecs.q8_0_dequantize(d_t, qs_t), bench_codecs.ref_q8_0_dequantize(d_t, qs_t))

    # Empty array
    empty = np.empty((2, 0, 64), dtype=np.float32)
    de, qse = codecs.q8_0_quantize(empty)
    assert de.shape == (2, 0, 2) and qse.shape == (2, 0, 2, 32)
    assert codecs.q8_0_dequantize(de, qse).shape == (2, 0, 64)


def test_q8_0_decode_packed_token_window_bit_exact(monkeypatch):
    monkeypatch.setattr(codecs, "CHUNK_VALUES", 384)  # 3 token rows per tile
    rng = np.random.default_rng(12)
    records = np.empty((3, 17, 4), dtype=codecs.Q8_0_BLOCK)
    records["qs"] = rng.integers(-128, 128, (3, 17, 4, 32), dtype=np.int8)
    scale_bits = [0x0000, 0x8000, 0x0001, 0x8001, 0x7BFF, 0xFBFF, 0x0400, 0x3C00]
    records["d"] = rng.choice(np.array(scale_bits, dtype=np.uint16).view(np.float16), size=records.shape)
    d, qs = codecs.q8_0_unpack(records.tobytes(), (3, 17), 128)
    kv = tensor.EncodedTensor(tensor.Q8_0, (3, 17, 128), data={"d": d, "qs": qs})
    window = wire.slice_tokens(kv, 2, 13)

    expected = bench_codecs.ref_q8_0_dequantize(d, qs)
    np.testing.assert_array_equal(window.decode().view(np.uint32), expected[:, 2:13].view(np.uint32))
    reversed_rows = codecs.q8_0_dequantize(d[:, 12:1:-2], qs[:, 12:1:-2])
    np.testing.assert_array_equal(reversed_rows.view(np.uint32), expected[:, 12:1:-2].view(np.uint32))


def test_q8_0_decode_packed_window_scratch_is_bounded(monkeypatch):
    monkeypatch.setattr(codecs, "CHUNK_VALUES", 1 << 12)
    records = np.zeros((4, 8194, 4), dtype=codecs.Q8_0_BLOCK)[:, 1:-1]
    output_bytes = records.size * codecs.QK8_0 * np.dtype(np.float32).itemsize
    assert _peak(lambda: codecs.q8_0_dequantize(records["d"], records["qs"])) < output_bytes + (1 << 18)


# ---------------------------------------------------------------------------
# 3. MLX affine 2-bit / 4-bit / 8-bit pack, unpack, and fused dequantize
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("scale_dtype", ["f32", "f16", "bf16"])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_mlx_affine_lut_pack_unpack_dequant_bit_exact(monkeypatch, bits, scale_dtype, group_size):
    monkeypatch.setattr(codecs, "CHUNK_VALUES", 128)
    rng = np.random.default_rng(bits * 100 + group_size)
    heads, tokens, dim = 2, 7, 128
    q = rng.integers(0, 1 << bits, (heads, tokens, dim), dtype=np.uint32)

    wq = codecs.mlx_affine_pack(q, bits)
    wq_ref = bench_codecs.ref_mlx_affine_pack(q, bits)
    assert wq.dtype == np.uint32 and np.array_equal(wq, wq_ref)
    assert np.array_equal(codecs.mlx_affine_unpack(wq, bits), q)

    sb_shape = (heads, tokens, dim // group_size)
    scales_f32 = codecs.round_to(rng.random(sb_shape).astype(np.float32) * 2.0, scale_dtype)
    biases_f32 = codecs.round_to(rng.standard_normal(sb_shape).astype(np.float32), scale_dtype)
    if scale_dtype == "bf16":
        scales = codecs.f32_to_bf16_bits(scales_f32)
        biases = codecs.f32_to_bf16_bits(biases_f32)
    elif scale_dtype == "f16":
        scales, biases = scales_f32.astype(np.float16), biases_f32.astype(np.float16)
    else:
        scales, biases = scales_f32, biases_f32

    got = codecs.mlx_affine_dequantize(wq, scales, biases, group_size, bits, scale_dtype)
    want = bench_codecs.ref_mlx_affine_dequantize(wq, scales, biases, group_size, bits, scale_dtype)
    assert got.dtype == np.float32 and np.array_equal(got, want)

    # Empty array safety
    wq_empty = np.empty((2, 0, dim // (32 // bits)), dtype=np.uint32)
    s_empty = np.empty((2, 0, dim // group_size), dtype=scales.dtype)
    b_empty = np.empty((2, 0, dim // group_size), dtype=biases.dtype)
    assert codecs.mlx_affine_dequantize(wq_empty, s_empty, b_empty, group_size, bits, scale_dtype).shape == (
        2, 0, dim
    )


# ---------------------------------------------------------------------------
# 4. Bounded peak memory (O(CHUNK_VALUES) temporaries, never full-tensor copies)
# ---------------------------------------------------------------------------

def test_bf16_and_mlx_4bit_temporaries_do_not_scale_with_context(monkeypatch):
    monkeypatch.setattr(codecs, "CHUNK_VALUES", 1 << 14)
    rng = np.random.default_rng(20)
    x = rng.standard_normal((2, 4096, 128)).astype(np.float32)  # 4 MiB float32
    bf16 = codecs.f32_to_bf16_bits(x)                           # 2 MiB uint16
    spare = 1 << 20  # 1 MiB chunk scratch + bookkeeping headroom

    assert _peak(lambda: codecs.f32_to_bf16_bits(x)) < bf16.nbytes + spare
    assert _peak(lambda: codecs.bf16_bits_to_f32(bf16)) < x.nbytes + spare

    for bits in (2, 4, 8):
        wq = rng.integers(0, 2**32, (2, 4096, 128 // (32 // bits)), dtype=np.uint32)
        s = np.ones((2, 4096, 2), dtype=np.float32)
        b = np.zeros((2, 4096, 2), dtype=np.float32)
        assert _peak(lambda wq=wq, s=s, b=b, bits=bits: codecs.mlx_affine_dequantize(wq, s, b, 64, bits, "f32")) < (
            x.nbytes + spare
        )


def test_bench_codecs_abba_smoke():
    report = bench_codecs.run_benchmark(heads=2, tokens=128, dim=128, rounds=1)
    assert report["all_bit_exact"] is True
    for arm_name, stats in report["arms"].items():
        assert stats["bit_exact"] is True, arm_name
        assert stats["wall_speedup_x"] > 0.0
