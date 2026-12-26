from __future__ import annotations

import ctypes as ct
import struct
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

TIER2_DIR = Path(__file__).resolve().parents[2] / "tier2-ane"
if str(TIER2_DIR) not in sys.path:
    sys.path.insert(0, str(TIER2_DIR))

from kv_handoff_bench import attention_reference, benchmark, emit_projection  # noqa: E402
from tier2_ane import kv_handoff as kv  # noqa: E402


@pytest.mark.parametrize("layout", [kv.Layout(2, 3, 5, 7), kv.Layout(2, 8, 2048, 128)])
def test_layout_is_dense_across_planes_and_texture_rows(layout):
    desc = layout.descriptor()
    width, height = layout.texture_shape
    assert desc["shape"] == layout.shape
    assert desc["row_bytes"] == width * 2 and width % 256 == 0
    assert (height - 1) * width < layout.texels <= height * width
    assert width <= 16384 and height <= 16384
    assert layout.nbytes == 2 * layout.layers * 2 * layout.heads * layout.tokens * layout.dim
    assert bytes(layout.native()) == struct.pack("<6I", layout.layers, layout.heads, layout.tokens,
                                                 layout.dim, width, height)
    # Independently check the shader's address arithmetic against the Python
    # shape, using the last value row across all planes/layers and head widths.
    first = (layout.layers - 1, 1, layout.heads - 1, layout.tokens - 1, 0)
    row = layout.tokens * layout.dim
    k0 = first[0] * 2 * layout.heads * row + first[2] * row
    flat = k0 + layout.heads * row + first[3] * layout.dim
    assert flat == np.ravel_multi_index(first, layout.shape)
    assert flat + layout.dim == layout.texels


def test_surface_cannot_silently_wrap_texture_geometry():
    with pytest.raises(ValueError, match="one Metal"):
        kv.Layout(64, 32, 32768, 128)


def test_native_binding_passes_borrowed_inputs_and_closes_on_error(monkeypatch, tmp_path):
    layout = kv.Layout(1, 1, 3, 2)
    x = np.zeros((3, 4), dtype=np.float16)
    q = np.ones(layout.query_shape, dtype=np.float32)

    def sample(handle, copied, input_ptr, query_ptr, output_ptr, timing_ptr):
        assert (handle, copied, input_ptr, query_ptr) == (7, False, x.ctypes.data, q.ctypes.data)
        ct.c_float.from_address(output_ptr).value = 3.0
        ct.c_float.from_address(output_ptr + 4).value = 4.0
        timing = ct.cast(timing_ptr, ct.POINTER(kv._Timing)).contents
        timing.prefill_ns, timing.attach_ns, timing.decode_ns = 10, 20, 30
        return 0

    lib = Mock(kv_open=Mock(return_value=7), kv_sample=Mock(side_effect=sample), kv_close=Mock())
    monkeypatch.setattr(kv.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(kv.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(kv.ct, "CDLL", lambda _: lib)
    with (
        pytest.raises(RuntimeError, match="surface attach"),
        kv.mac_session(tmp_path / "lib", tmp_path / "mil", tmp_path / "w", tmp_path / "shader",
                       layout, input_shape=x.shape) as session,
    ):
        assert lib.kv_open.call_args.args[-1] == x.nbytes
        result = session.sample(x, q, copied=False)
        np.testing.assert_array_equal(result.values, [[[3.0, 4.0]]])
        assert (result.prefill_ns, result.attach_ns, result.decode_ns, result.copied_kv_bytes) == (10, 20, 30, 0)
        lib.kv_sample.side_effect = None
        lib.kv_sample.return_value = -2
        session.sample(x, q, copied=False)
    lib.kv_close.assert_called_once_with(7)
    with pytest.raises(RuntimeError, match="session has closed"):
        session.sample(x, q, copied=False)
    assert lib.kv_sample.call_count == 2


def test_projection_fixture_emits_expected_dense_output(tmp_path):
    layout = kv.Layout(2, 3, 4, 4)
    mil, blob = emit_projection(tmp_path, layout)
    assert "[48, 4]" in mil.read_text()
    buf = blob.read_bytes()
    assert struct.unpack_from("<II", buf) == (1, 2)
    weights = np.frombuffer(buf, "<f2", offset=128).reshape(4, 4)
    vector = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float16)
    np.testing.assert_array_equal(vector @ weights, [4.0, -1.0, 2.0, -3.0])


def test_reference_attention_matches_hand_calculated_per_head_results():
    data = np.array([[[[[0.0], [1.0]], [[0.0], [0.0]]], [[[2.0], [6.0]], [[1.0], [9.0]]]]])
    query = np.array([[[np.log(3)], [2.0]]], dtype=np.float32)
    np.testing.assert_allclose(attention_reference(data, query), [[[5.0], [5.0]]], rtol=1e-6)


class _CPUFixture:
    """Test the harness orchestration; this is not a native benchmark."""

    def __init__(self, broken=None):
        self.arms = []
        self.prompts = []
        self.broken = broken

    def sample(self, x, q, *, copied):
        self.arms.append(copied)
        self.prompts.append(x.tobytes())
        gain = np.array([0.5, -0.5], dtype=np.float16)
        cache = x[..., [1, 0]] * gain
        if self.broken == "both":
            cache = x  # both arms agree, but read producer inputs instead of outputs
        values = attention_reference(cache, q)
        if (self.broken == "copied") and copied:
            values.flat[0] += 1
        cost = len(self.arms) + (20 if copied else 0)
        nbytes = x.nbytes if copied or self.broken == "volume" else 0
        return kv.Sample(values, 3, cost, 7, nbytes)


def test_harness_uses_paired_abba_and_excludes_warmups():
    layout = kv.Layout(2, 2, 8, 2)
    fixture = _CPUFixture()
    result = benchmark(fixture, layout, quartets=2, seed=111)
    assert fixture.arms == [False, True, True, False] * 3
    assert fixture.prompts == [p for p in fixture.prompts[::4] for _ in range(4)]
    assert len(set(fixture.prompts)) == 3
    assert result["bit_exact_arms"] and result["samples_per_arm"] == 4
    assert result["shared"]["handoff"] == {"median_ns": 8.5, "p95_ns": 12}
    assert result["copied"]["combined"] == {"median_ns": 38.5, "p95_ns": 41}
    assert result["shared"]["copied_kv_bytes_per_sample"] == 0
    assert result["copied"]["copied_kv_bytes_per_sample"] == layout.nbytes


@pytest.mark.parametrize(("broken", "message"), [("copied", "bit-identical"), ("both", "independently"),
                                                  ("volume", "copy volume")])
def test_harness_refuses_non_parity_or_a_copied_fast_path(broken, message):
    with pytest.raises(ValueError, match=message):
        benchmark(_CPUFixture(broken), kv.Layout(2, 2, 8, 2), quartets=1, seed=111)
