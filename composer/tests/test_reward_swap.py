"""Synthetic multi-objective engine verification: no GPU or model weights."""
import struct
from array import array

import pytest

from hccomposer.reward_swap import Measurement, exact_fp32, select, tune


def fp32(*values):
    return struct.pack(f">{len(values)}f", *values)


def measurements():
    reference = fp32(1.0, -0.0, 4.0)
    return reference, [
        Measurement("fast", latency_s=1.0, vram_bytes=12, output=reference),
        Measurement("small", latency_s=2.0, vram_bytes=4, output=reference),
        Measurement("dominated", latency_s=3.0, vram_bytes=16, output=reference),
        Measurement("lossy", latency_s=0.1, vram_bytes=1, output=fp32(1.0000001192092896, -0.0, 4.0)),
    ]


def test_reward_swap_uses_the_pareto_frontier_and_never_admits_ulp_drift():
    reference, engines = measurements()
    latency = select(engines, reference_output=reference, reward="latency")
    vram = select(engines, reference_output=reference, reward="vram")

    assert latency.chosen == "fast"
    assert vram.chosen == "small"
    assert latency.frontier == ("fast", "small")
    assert latency.rejected == {"lossy": "0-ULP parity", "dominated": "dominated"}


def test_latency_and_vram_limits_are_hard_gates():
    reference, engines = measurements()
    verdict = select(engines[:2], reference_output=reference, reward="latency", latency_limit_s=1.5, vram_limit_bytes=8)
    assert verdict.chosen is None
    assert verdict.rejected == {"fast": "VRAM limit", "small": "latency limit"}


def test_resource_limits_include_their_exact_boundaries():
    reference = fp32(1.0)
    verdict = select(
        [Measurement("boundary", 0.5, 0, reference)], reference_output=reference,
        reward="latency", latency_limit_s=0.5, vram_limit_bytes=0,
    )
    assert verdict.chosen == "boundary"
    empty = select([], reference_output=reference, reward="latency", latency_limit_s=0.0, vram_limit_bytes=0)
    assert empty.chosen is None


@pytest.mark.parametrize("latency,vram", [
    (0.0, 1), (float("nan"), 1), (float("inf"), 1), (1.0, -1),
    (1.0, float("nan")), (1.0, float("inf")), (1.0, 1.5),
    (10 ** 400, 1), (1.0, 10 ** 400),
])
def test_invalid_metrics_cannot_win(latency, vram):
    reference = fp32(1.0)
    verdict = select([Measurement("bad", latency, vram, reference)], reference_output=reference, reward="latency")
    assert verdict.chosen is None and verdict.rejected == {"bad": "invalid metrics"}


@pytest.mark.parametrize("limits", [
    {"latency_limit_s": float("nan")}, {"latency_limit_s": float("inf")},
    {"vram_limit_bytes": float("nan")}, {"vram_limit_bytes": float("inf")}, {"vram_limit_bytes": -1},
    {"latency_limit_s": -1}, {"latency_limit_s": True}, {"vram_limit_bytes": True},
    {"latency_limit_s": 10 ** 400},
])
def test_nonfinite_or_invalid_limits_are_refused(limits):
    reference = fp32(1.0)
    with pytest.raises(ValueError, match="limits"):
        select([Measurement("engine", 1.0, 0, reference)], reference_output=reference, reward="latency", **limits)


def test_equal_objectives_do_not_hide_dominance_or_identical_frontier_entries():
    reference = fp32(1.0)
    verdict = select([
        Measurement("same-time-smaller", 1.0, 4, reference),
        Measurement("same-time-larger", 1.0, 12, reference),
        Measurement("same-memory-slower", 2.0, 4, reference),
        Measurement("identical", 1.0, 4, reference),
        Measurement("zero-vram", 3.0, 0, reference),
    ], reference_output=reference, reward="latency")
    assert verdict.frontier == ("same-time-smaller", "identical", "zero-vram")
    assert verdict.rejected == {"same-time-larger": "dominated", "same-memory-slower": "dominated"}


def test_duplicate_names_cannot_win_through_either_entry_point():
    reference = fp32(1.0)
    off = fp32(1.0000001192092896)
    verdict = select([
        Measurement("same", 1.0, 1, off), Measurement("same", 2.0, 2, reference),
    ], reference_output=reference, reward="latency")
    assert verdict.chosen is None and verdict.rejected == {"same": "duplicate engine"}

    outputs = iter([off, reference])
    result = tune(
        candidates=["same", "same"], bench=lambda cfg: pytest.fail("duplicate was benchmarked"),
        parity=lambda cfg: pytest.fail("duplicate was parity checked"), reward="latency",
        vram=lambda cfg: 1, output_bits=lambda cfg: next(outputs), reference_bits=reference,
    )
    assert result.chosen is None and result.rejected == {"same": ("duplicate engine",)}


def test_byte_and_float_memoryviews_compare_as_raw_bytes():
    reference = memoryview(array("f", [1.0, -0.0]))
    assert exact_fp32(reference, memoryview(array("f", [1.0, -0.0])))
    raw = fp32(1.0, -0.0)
    assert exact_fp32(memoryview(raw), memoryview(raw))


@pytest.mark.parametrize("buffer", [memoryview(array("d", [1.0])), memoryview(array("h", [1])), [1.0]])
def test_non_fp32_buffers_are_refused(buffer):
    with pytest.raises(ValueError, match="FP32 output"):
        exact_fp32(fp32(1.0), buffer)


def test_typed_float_memoryview_preserves_the_sign_of_zero():
    reference = memoryview(array("f", [1.0, -0.0, 2.0, 3.0]))
    changed = array("f", [1.0, -0.0, 2.0, 3.0])
    changed[1] = 0.0
    output = memoryview(changed)
    assert not exact_fp32(reference, output)
    verdict = select([Measurement("signed-zero", 1.0, 1, output)], reference_output=reference, reward="latency")
    assert verdict.chosen is None and verdict.rejected == {"signed-zero": "0-ULP parity"}


def test_zero_ulp_requires_nonempty_aligned_raw_fp32_and_exact_sign_bits():
    reference = fp32(1.0, -0.0)
    verdict = select(
        [Measurement("sign", 1.0, 1, fp32(1.0, 0.0)), Measurement("empty", 0.1, 0, b"")],
        reference_output=reference,
        reward="latency",
    )
    assert verdict.chosen is None
    assert verdict.rejected == {"sign": "0-ULP parity", "empty": "0-ULP parity"}
    with pytest.raises(ValueError, match="non-empty FP32"):
        select([], reference_output=b"bad", reward="latency")
