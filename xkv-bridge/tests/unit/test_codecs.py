import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from xkv import codecs

ROOT = Path(__file__).resolve().parents[2]


def test_bf16_every_finite_pattern_roundtrips():
    bits = np.arange(1 << 16, dtype=np.uint16)
    f = codecs.bf16_bits_to_f32(bits)
    finite = np.isfinite(f)
    assert np.array_equal(codecs.f32_to_bf16_bits(f[finite]), bits[finite])


def test_bf16_rounds_ties_to_even():
    one = np.float32(1.0).view(np.uint32)
    half_ulp = np.uint32(1 << 15)
    ties = np.array([one + half_ulp, one + 3 * half_ulp], dtype=np.uint32).view(np.float32)
    assert codecs.f32_to_bf16_bits(ties).tolist() == [0x3F80, 0x3F82]


def test_e4m3_table_anchor_values():
    t = codecs.E4M3_TABLE
    assert t[0x7E] == 448.0 and t[0x01] == 2.0**-9 and t[0x08] == 2.0**-6 and t[0x38] == 1.0
    assert np.isnan(t[0x7F]) and np.isnan(t[0xFF]) and t[0xFE] == -448.0


def test_e4m3_every_finite_code_roundtrips():
    codes = np.array([c for c in range(256) if c not in (0x7F, 0xFF)], dtype=np.uint8)
    assert np.array_equal(codecs.f8e4m3_encode(codecs.f8e4m3_decode(codes)), codes)


def test_e4m3_rounding_and_saturation():
    x = np.array([1.0625, 1.1875, 463.9, 464.0, -1e9, np.inf, np.nan], dtype=np.float32)
    assert codecs.f8e4m3_encode(x).tolist() == [0x38, 0x3A, 0x7E, 0x7E, 0xFE, 0x7E, 0x7F]


def test_e4m3_table_encode_matches_nearest_search():
    # Every high half of a float32 with the low halves that decide a tie:
    # exact, just above, around the middle, and the largest.
    high = np.arange(1 << 16, dtype=np.uint32) << 16
    for low in (0x0000, 0x0001, 0x7FFF, 0x8000, 0xFFFF):
        x = (high | np.uint32(low)).view(np.float32)
        assert np.array_equal(codecs.f8e4m3_encode(x), codecs._e4m3_nearest(x)), hex(low)


def test_codecs_import_without_warnings():
    # The e4m3 table is built at import from every high half, signaling NaNs included.
    subprocess.run([sys.executable, "-W", "error", "-c", "import xkv.codecs"], cwd=ROOT, check=True)


def test_e4m3_encode_keeps_shape_order_and_input():
    x = np.random.default_rng(3).standard_normal((3, 700, 64), dtype=np.float32) * 20  # more than one pass
    assert x.size > codecs.CHUNK_VALUES
    before = x.copy()
    want = codecs._e4m3_nearest(x)
    assert np.array_equal(codecs.f8e4m3_encode(x), want)
    assert np.array_equal(codecs.f8e4m3_encode(x.transpose(2, 0, 1)), want.transpose(2, 0, 1))
    assert np.array_equal(codecs.f8e4m3_encode(x[:, ::-3]), want[:, ::-3])
    assert np.array_equal(x, before)
    assert codecs.f8e4m3_encode(np.float32(1.0)).shape == ()
    assert codecs.f8e4m3_encode(np.empty((2, 0, 4), np.float32)).shape == (2, 0, 4)


def test_e4m3_matches_torch_saturating_cast():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(4)
    x = np.concatenate(
        [
            rng.standard_normal(1 << 16) * 10.0 ** rng.integers(-4, 3, 1 << 16),
            codecs.E4M3_TABLE[np.isfinite(codecs.E4M3_TABLE)],
            (codecs.E4M3_TABLE[1:0x7E] + codecs.E4M3_TABLE[2:0x7F]) / 2,
        ]
    ).astype(np.float32)
    ref = torch.from_numpy(x).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    assert np.array_equal(codecs.f8e4m3_encode(x), ref)


def test_q8_0_matches_gguf_reference_bit_for_bit():
    quants = pytest.importorskip("gguf.quants")
    gguf = pytest.importorskip("gguf")
    x = np.random.default_rng(1).standard_normal((64, 128)).astype(np.float32) * 3
    x[3, :32] = 0
    ref = quants.quantize(x, gguf.GGMLQuantizationType.Q8_0).tobytes()
    assert codecs.q8_0_pack(*codecs.q8_0_quantize(x)) == ref


@pytest.mark.parametrize("scale_dtype", ["f32", "f16"])
def test_q8_0_blocks_survive_mlx_affine8_byte_for_byte(scale_dtype):
    x = np.random.default_rng(2).standard_normal((4, 9, 64)).astype(np.float32)
    d, qs = codecs.q8_0_quantize(x)
    wq, s, b = codecs.q8_0_to_mlx_affine8(d, qs, scale_dtype)
    d2, qs2, exact = codecs.mlx_affine8_to_q8_0(wq, s, b, 32, scale_dtype)
    assert exact and np.array_equal(d2, d) and np.array_equal(qs2, qs)
    values_equal = np.array_equal(
        codecs.mlx_affine_dequantize(wq, s, b, 32, 8, scale_dtype), codecs.q8_0_dequantize(d, qs)
    )
    assert values_equal == (scale_dtype == "f32")


def test_mlx_affine8_with_free_bias_requantizes():
    rng = np.random.default_rng(3)
    q = rng.integers(0, 256, (2, 3, 64)).astype(np.uint32)
    wq = codecs.mlx_affine_pack(q, 8)
    s = np.full((2, 3, 1), 0.01, np.float16)
    b = np.full((2, 3, 1), 0.3, np.float16)
    d, qs, exact = codecs.mlx_affine8_to_q8_0(wq, s, b, 64, "f16")
    assert not exact
    ref = codecs.mlx_affine_dequantize(wq, s, b, 64, 8, "f16")
    assert np.abs(codecs.q8_0_dequantize(d, qs) - ref).max() <= np.abs(ref).max() / 127


@pytest.mark.parametrize("bits", [4, 8])
def test_affine_pack_unpack(bits):
    q = np.random.default_rng(bits).integers(0, 1 << bits, (3, 5, 64)).astype(np.uint32)
    assert np.array_equal(codecs.mlx_affine_unpack(codecs.mlx_affine_pack(q, bits), bits), q)
