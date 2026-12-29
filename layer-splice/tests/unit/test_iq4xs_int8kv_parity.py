"""Deterministic llama.cpp vs strata-q4 IQ4_XS + INT8 KV parity, plus Lean pin hygiene.

Golden IQ4_XS values are computed from the published nibble table in this file.
They are not produced by calling the codecs under test.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "layer-splice"))

import layersplice.iq4xs_int8kv as iq4xs_int8kv  # noqa: E402
from layersplice.iq4xs_int8kv import (  # noqa: E402
    KVALUES_IQ4NL,
    f16_bits_to_f32,
    f32_to_f16_bits,
    kv_parity_matrix,
    lcg_row,
    llama_iq4_xs_dequantize,
    llama_kv_plane_bytes,
    llama_q8_0_dequantize,
    llama_q8_0_error_bound,
    llama_q8_0_quantize,
    pack_iq4_xs_block,
    round_half_away,
    round_nearest_even,
    strata_int8_dequantize,
    strata_int8_error_bound,
    strata_int8_quantize,
    strata_iq4_xs_dequantize,
    strata_kv_per_cell_bytes,
    strata_kv_pool_bytes,
)

# ib=0 level 33 (dl = d); every other 32-wide block level 32 (dl = 0).
_SCALES_H = 0xAAAA
_SCALES_L = bytes((0x01, 0x00, 0x00, 0x00))


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _golden_iq4_row(scale: float) -> list[float]:
    local = scale * (33 - 32)
    quiet = scale * (32 - 32)
    row = [quiet] * 256
    for item in range(16):
        row[item] = local * KVALUES_IQ4NL[0]
        row[16 + item] = local * KVALUES_IQ4NL[8 if item == 0 else 0]
    return row


def _iq4_blob(scale: float = 1.0) -> bytes:
    qs = bytearray(128)
    qs[0] = 0x80  # low nibble 0 -> -127, high nibble 8 -> 1
    return pack_iq4_xs_block(scale, _SCALES_H, _SCALES_L, bytes(qs))


def test_iq4_xs_engines_match_hand_golden_and_each_other():
    blob = _iq4_blob(1.0) + _iq4_blob(0.5)
    assert len(blob) == 272
    expected = _golden_iq4_row(1.0) + _golden_iq4_row(0.5)
    llama = llama_iq4_xs_dequantize(blob)
    strata = strata_iq4_xs_dequantize(blob)
    assert llama == pytest.approx(expected)
    assert strata == pytest.approx(expected)
    assert llama[0] == pytest.approx(-127.0)
    assert llama[16] == pytest.approx(1.0)
    assert llama[32] == 0.0
    assert llama[256] == pytest.approx(-63.5)
    assert llama[272] == pytest.approx(0.5)


def test_iq4_xs_negative_level_flips_the_grid():
    # level 31 -> dl = -d. Low nibble 8 selects grid value 1.
    scales_h = (0xAAAA & ~0x3) | 0x1
    scales_l = bytearray(4)
    scales_l[0] = 0x0F
    qs = bytearray(128)
    qs[0] = 0x08
    blob = pack_iq4_xs_block(1.0, scales_h, bytes(scales_l), bytes(qs))
    assert llama_iq4_xs_dequantize(blob)[0] == pytest.approx(-1.0)
    assert strata_iq4_xs_dequantize(blob)[0] == pytest.approx(-1.0)


def test_rounding_rules_match_c_roundf_and_cuda_rn():
    assert round_half_away(0.5) == 1
    assert round_half_away(-0.5) == -1
    assert round_nearest_even(0.5) == 0
    assert round_nearest_even(-0.5) == 0
    assert round_nearest_even(1.5) == 2


# SHA-256 of the blocks quantize_row_q8_0_ref writes for lcg_row(0x1045, 4096) * 2**exponent, from the
# loop in llama.cpp fb8774a7 compiled with gcc -O2 -ffp-contract=off. The last two have fp16 subnormal scales.
GGML_Q8_0 = {
    0: "0101ea015c1adc47061dc085cfb356dc1ba3753dac2f543b515ad3a375ab7b14",
    10: "bbb684be60c96397a3fd824463db4036d5a6db7a7ee2005202c19cd7cc0d5f6e",
    -8: "d945b3e2963359cb28e6ad850c546b4b45be242cc62a039bd970b401ee169079",
    -14: "bdc2a81832a49bffdb929ed7d09e714a07d98ac56288274ca75dc4773eeb59cb",
}


@pytest.mark.parametrize("exponent", GGML_Q8_0)
def test_q8_0_bytes_match_compiled_ggml(exponent):
    row = [value * 2.0**exponent for value in lcg_row(0x1045, 4096)]
    assert hashlib.sha256(llama_q8_0_quantize(row)).hexdigest() == GGML_Q8_0[exponent]


def test_q8_0_peak_keeps_its_sign_when_the_stored_scale_rounds_down():
    # scale = 1.4 * 2**-24 stores as 2**-24. Dividing by the stored scale gives code 178, which wraps to -78.
    peak = 127 * 1.4 * 2.0**-24
    blob = llama_q8_0_quantize([peak, -peak] * 16)
    assert struct.unpack_from("<2b", blob, 2) == (127, -127)


@pytest.mark.parametrize(
    ("group", "roundtrip", "bound"),
    [
        (32, lambda row: llama_q8_0_dequantize(llama_q8_0_quantize(row)), llama_q8_0_error_bound),
        (64, lambda row: strata_int8_dequantize(*strata_int8_quantize(row)), strata_int8_error_bound),
    ],
    ids=["llamacpp", "strata-q4"],
)
def test_int8_error_bound_holds_and_is_tight(group, roundtrip, bound):
    tightest = 0.0
    for step in range(240):  # peaks from below the smallest fp16 scale to 2**6, at every rounding phase
        peak = f32(127 * 2.0 ** (-26 + step * 32 / 240))
        scale = peak / 127
        # Values halfway between codes are the worst case.
        row = [peak, *(f32(min(peak, (code * 2 % 127 + 0.5) * scale)) for code in range(group - 1))]
        error = max(abs(a - b) for a, b in zip(row, roundtrip(row), strict=True))
        assert error <= bound(peak)
        tightest = max(tightest, error / bound(peak))
    assert tightest > 0.99
    assert bound(0.0) == 0.0


def test_q8_0_error_bound_is_a_fixed_share_of_the_peak():
    for peak in (127 * 2.0**-14, 0.05, 1.0, 37.5, 4096.0):
        assert llama_q8_0_error_bound(peak) < 0.00443 * peak
        assert strata_int8_error_bound(peak) < 0.00395 * peak


def test_int8_kv_matrix_is_deterministic_and_bounded():
    head_dim = 128
    fixtures = {
        "zeros": [0.0] * head_dim,
        "ones": [1.0] * head_dim,
        "alternating": [1.25 if index % 2 == 0 else -0.75 for index in range(head_dim)],
        "boundary": [8.0] * 32 + [0.05] * 32 + [8.0] * 32 + [0.05] * 32,
        "lcg": lcg_row(0x1045, head_dim),
    }
    first = kv_parity_matrix(fixtures, n_kv_heads=1, head_dim=head_dim, n_tokens=1)
    second = kv_parity_matrix(fixtures, n_kv_heads=1, head_dim=head_dim, n_tokens=1)
    assert first == second
    by_key = {(cell.engine, cell.fixture): cell for cell in first}
    assert set(by_key) == {("llamacpp", name) for name in fixtures} | {
        ("strata-q4", name) for name in fixtures
    }

    zeros = by_key[("llamacpp", "zeros")]
    assert zeros.max_abs_err == 0.0
    assert by_key[("strata-q4", "zeros")].max_abs_err == 0.0
    assert zeros.nbytes == 34 * (head_dim // 32)
    assert by_key[("strata-q4", "zeros")].nbytes == head_dim + 2 * (head_dim // 64)

    for name in fixtures:
        cells = [by_key[(engine, name)] for engine in ("llamacpp", "strata-q4")]
        for cell in cells:
            assert cell.max_abs_err <= cell.err_bound
            assert cell.max_cross_err <= sum(each.err_bound for each in cells)

    llama_quiet = max(
        abs(original - got)
        for original, got in zip(
            fixtures["boundary"][32:64],
            llama_q8_0_dequantize(llama_q8_0_quantize(fixtures["boundary"]))[32:64],
            strict=True,
        )
    )
    strata_codes, strata_scales = strata_int8_quantize(fixtures["boundary"])
    strata_quiet = max(
        abs(original - got)
        for original, got in zip(
            fixtures["boundary"][32:64],
            strata_int8_dequantize(strata_codes, strata_scales)[32:64],
            strict=True,
        )
    )
    assert strata_quiet > llama_quiet * 10


def test_published_byte_budgets_and_page_rounding():
    assert llama_kv_plane_bytes(10, 2, 64, 4, "q8_0") * 32 == llama_kv_plane_bytes(
        10, 2, 64, 4, "f16"
    ) * 17
    assert llama_kv_plane_bytes(10, 2, 30, 4, "q8_0") == 0
    assert strata_kv_per_cell_bytes(2, 256, "int8") == 1056
    assert strata_kv_per_cell_bytes(2, 48, "int8") == 0
    # 5 tokens occupy 2 pages of 4.
    assert strata_kv_pool_bytes(1, 2, 256, 5, "int8") == 2 * 4 * 1056
    assert strata_kv_pool_bytes(1, 2, 256, 0, "int8") == 0


def test_fp16_scale_matches_numpy_and_rejects_short_rows():
    numpy = pytest.importorskip("numpy")
    samples = [0.0, -0.0, 1.0, -1.0, 1.0 / 127.0, 8.0 / 127.0, 1e-8, 65504.0]
    for sample in samples:
        bits = f32_to_f16_bits(sample)
        expected = int(numpy.float16(sample).view(numpy.uint16))
        assert bits == expected
        assert f16_bits_to_f32(bits) == float(numpy.float16(sample))
    with pytest.raises(ValueError, match="multiple of 32"):
        llama_q8_0_quantize([1.0] * 16)
    with pytest.raises(ValueError, match="multiple of 64"):
        strata_int8_quantize([1.0] * 32)
    with pytest.raises(ValueError, match="finite"):
        llama_q8_0_quantize([math.nan] * 32)


def test_q8_0_bytes_round_trip_the_peak_code():
    row = [127.0] * 32
    blob = llama_q8_0_quantize(row)
    assert len(blob) == 34
    scale = f16_bits_to_f32(struct.unpack_from("<H", blob)[0])
    assert scale == pytest.approx(1.0, abs=1e-3)
    assert llama_q8_0_dequantize(blob) == pytest.approx([127.0 * scale] * 32)


def test_strata_empty_scales_match_scalar_and_still_validate_length():
    assert strata_int8_dequantize([], []) == iq4xs_int8kv._strata_int8_dequantize_ref([], []) == []
    with pytest.raises(ValueError, match="one scale"):
        strata_int8_dequantize([0], [])


def test_q8_0_subnormal_scale_inverse_overflow_matches_scalar():
    # The zero entries would produce NaNs if multiplied by an infinite inverse.
    values = [1.0] * 32 + [1e-38] + [0.0] * 31
    with pytest.raises(OverflowError):
        iq4xs_int8kv._llama_q8_0_quantize_ref(values)
    with pytest.raises(OverflowError):
        llama_q8_0_quantize(values)


def test_vectorized_codecs_match_scalar_reference_twins():
    numpy = pytest.importorskip("numpy")
    rng = numpy.random.default_rng(7331)

    for n in (64, 4096, 64000):
        values = (rng.standard_normal(n) * 5).tolist()
        blob = llama_q8_0_quantize(values)
        assert blob == iq4xs_int8kv._llama_q8_0_quantize_ref(values)
        assert llama_q8_0_dequantize(blob) == iq4xs_int8kv._llama_q8_0_dequantize_ref(blob)
        codes, scales = strata_int8_quantize(values)
        ref_codes, ref_scales = iq4xs_int8kv._strata_int8_quantize_ref(values)
        assert codes == ref_codes and scales == ref_scales
        assert strata_int8_dequantize(codes, scales) == iq4xs_int8kv._strata_int8_dequantize_ref(codes, scales)

    # Dead groups, underflowed scales and the sign-wrapping peak edge.
    for edge in ([0.0] * 64, [1e-45] * 64, [peak := 127 * 1.4 * 2.0**-24, -peak] * 32):
        assert strata_int8_quantize(edge) == iq4xs_int8kv._strata_int8_quantize_ref(edge)

    # Both iq4_xs consumers walk the same nibbles as the scalar walks.
    parts = []
    for _ in range(64):
        scale = float(rng.uniform(0.0, 4.0))
        sh = int(rng.integers(0, 65536))
        sl = rng.integers(0, 256, 4).astype(numpy.uint8).tobytes()
        qs = rng.integers(0, 256, 128).astype(numpy.uint8).tobytes()
        try:
            parts.append(pack_iq4_xs_block(scale, sh, sl, qs))
        except ValueError:
            parts.append(pack_iq4_xs_block(1.0, sh, sl, qs))
    blob = b"".join(parts)
    assert llama_iq4_xs_dequantize(blob) == iq4xs_int8kv._llama_iq4_xs_dequantize_ref(blob)
    assert strata_iq4_xs_dequantize(blob) == iq4xs_int8kv._strata_iq4_xs_dequantize_ref(blob)


def _pin_table() -> dict[str, str]:
    script = (REPO / "formal/lean/verify_pin.py").read_text()
    module = ast.parse(script)
    for node in module.body:
        if isinstance(node, ast.Assign) and any(getattr(target, "id", "") == "PINS" for target in node.targets):
            value = ast.literal_eval(node.value)
            if not isinstance(value, dict):
                raise AssertionError("PINS is not a dict")
            return value
    raise AssertionError("verify_pin.py has no PINS table")


def test_lean_pin_hygiene_matches_the_tree_and_rejects_drift(tmp_path: Path):
    script = REPO / "formal/lean/verify_pin.py"
    pins = _pin_table()
    assert pins, "Lean source pin table is empty"
    for name, digest in pins.items():
        path = REPO / name
        assert len(digest) == 64 and all(ch in "0123456789abcdef" for ch in digest)
        assert not Path(name).is_absolute() and ".." not in Path(name).parts
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest

    toolchain = (REPO / "formal/lean/lean-toolchain").read_text().strip()
    assert toolchain.startswith("leanprover/lean4:v")
    assert toolchain.count(":") == 1 and " " not in toolchain
    gates = (REPO / ".github/workflows/gates.yaml").read_text()
    pin_at = gates.index("python3 verify_pin.py")
    assert pin_at < gates.index("python3 verify.py", pin_at)
    manifest = (REPO / "formal/lean/lake-manifest.json").read_text()
    parsed = json.loads(manifest)
    assert isinstance(parsed.get("fixedToolchain"), bool)
    for package in parsed.get("packages") or []:
        rev = package.get("rev", "")
        assert len(rev) == 40 and all(ch in "0123456789abcdef" for ch in rev)

    live = subprocess.run([sys.executable, str(script)], cwd=REPO, text=True, capture_output=True, check=False)
    assert live.returncode == 0, live.stdout + live.stderr
    assert live.stdout.strip() == f"{len(pins)} source pins match"

    copy = tmp_path / "formal/lean/verify_pin.py"
    copy.parent.mkdir(parents=True)
    copy.write_bytes(script.read_bytes())
    # Exercise the sample-window pin specifically: iterating the table alone
    # would also pass if an edit simply removed this header from the table.
    victim_name = "layer-splice/native/ls_q4_sample_window.h"
    victim_digest = pins[victim_name]
    victim = tmp_path / victim_name
    victim.parent.mkdir(parents=True, exist_ok=True)
    victim.write_bytes((REPO / victim_name).read_bytes() + b"\n")
    for name in pins:
        if name == victim_name:
            continue
        dest = tmp_path / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((REPO / name).read_bytes())
    drifted = subprocess.run(
        [sys.executable, str(copy)], cwd=tmp_path, text=True, capture_output=True, check=False
    )
    assert drifted.returncode != 0
    assert "Lean model needs review" in drifted.stderr + drifted.stdout
    assert victim_name in drifted.stderr + drifted.stdout
    assert victim_digest != hashlib.sha256(victim.read_bytes()).hexdigest()
