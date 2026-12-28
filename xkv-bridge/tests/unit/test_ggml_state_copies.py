"""parse/emit of a llama.cpp sequence state must not rebuild the state in fresh memory.

A 64K-token state is gigabytes; every extra full-size array costs a page fault per 4 KiB, which on the
prefill host measured about 240 MB/s (receipts/2026-12-17-serdes-profile). These tests pin that the layout
transforms stay lossless AND stay lazy: parse returns views of the blob, and emit copies a tensor once.
"""

import struct
import tracemalloc

import numpy as np
import pytest

from xkv import rope, wire
from xkv.engines import ggml_state
from xkv.tensor import BF16, F16, EncodedTensor

ELEM = {F16: np.dtype("<f2"), BF16: np.dtype("<u2")}
BASE = 10  # first token position


def _canonical(enc, h, s, d, n_layer, seed=5):
    """K and V as [h, s, d] arrays, the layout of EncodedTensor.data["x"]."""
    rng = np.random.default_rng(seed)

    def one():
        if enc == F16:
            return rng.standard_normal((h, s, d)).astype("<f2")
        return rng.integers(0, 65535, (h, s, d), dtype=np.uint16)

    return [one() for _ in range(n_layer)], [one() for _ in range(n_layer)]


def _pack(enc, ks, vs, v_trans):
    """llama.cpp's seq-state layout built by definition, independent of ggml_state.emit."""
    h, s, d = ks[0].shape
    it = ELEM[enc].itemsize
    out = [struct.pack("<IiII", ggml_state.IO_MAGIC, 0, 1, s)]
    out += [struct.pack("<iI", BASE + i, 1) + struct.pack("<i", 0) for i in range(s)]
    out.append(struct.pack("<IIII", int(v_trans), len(ks), 0, 0))
    for k in ks:
        out += [struct.pack("<iQ", ggml_state.GGML_TYPE_IDS[enc], h * d * it), k.transpose(1, 0, 2).tobytes()]
    for v in vs:
        if v_trans:
            out += [struct.pack("<iII", ggml_state.GGML_TYPE_IDS[enc], it, h * d), v.transpose(0, 2, 1).tobytes()]
        else:
            out += [struct.pack("<iQ", ggml_state.GGML_TYPE_IDS[enc], h * d * it), v.transpose(1, 0, 2).tobytes()]
    return b"".join(out)


def _fresh_state(enc, ks, vs, v_trans):
    def t(a):
        return EncodedTensor(enc, a.shape, rope.HF, 0, {"x": a})

    s = ks[0].shape[1]
    return ggml_state.GgmlSeqState(
        0, np.arange(BASE, BASE + s, dtype=np.int32), v_trans, 0, 0, [t(a) for a in ks], [t(a) for a in vs]
    )


def _peak(fn):
    tracemalloc.start()
    try:
        fn()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


SHAPES = [(3, 7, 64), (1, 300, 64), (2, 1025, 128)]  # s is not a multiple of any tile or chunk size


@pytest.mark.parametrize("enc", [F16, BF16])
@pytest.mark.parametrize("v_trans", [False, True])
@pytest.mark.parametrize(("h", "s", "d"), SHAPES)
def test_parse_returns_the_canonical_layout(enc, v_trans, h, s, d):
    ks, vs = _canonical(enc, h, s, d, 2)
    blob = _pack(enc, ks, vs, v_trans)
    st = ggml_state.parse(blob, h, d)
    for got, want in zip(st.k, ks, strict=True):
        assert got.shape == (h, s, d) and np.array_equal(got.data["x"], want)
    for got, want in zip(st.v, vs, strict=True):
        assert got.shape == (h, s, d) and np.array_equal(got.data["x"], want)
    assert st.positions.tolist() == list(range(BASE, BASE + s))


@pytest.mark.parametrize("enc", [F16, BF16])
@pytest.mark.parametrize("v_trans", [False, True])
@pytest.mark.parametrize(("h", "s", "d"), SHAPES)
def test_emit_matches_the_independent_layout(enc, v_trans, h, s, d):
    ks, vs = _canonical(enc, h, s, d, 2)
    assert ggml_state.emit(_fresh_state(enc, ks, vs, v_trans)) == _pack(enc, ks, vs, v_trans)


@pytest.mark.parametrize("v_trans", [False, True])
def test_emit_still_converts_a_tensor_whose_dtype_differs_from_its_encoding(v_trans):
    ks, vs = _canonical(F16, 2, 33, 64, 1)
    wide = _fresh_state(F16, [k.astype("<f4") for k in ks], [v.astype("<f4") for v in vs], v_trans)
    assert ggml_state.emit(wide) == _pack(F16, ks, vs, v_trans)


@pytest.mark.parametrize("v_trans", [False, True])
def test_parse_allocates_no_state_sized_arrays(v_trans):
    ks, vs = _canonical(F16, 8, 4096, 128, 2)
    blob = _pack(F16, ks, vs, v_trans)
    assert _peak(lambda: ggml_state.parse(blob, 8, 128)) < len(blob) // 10


@pytest.mark.parametrize("v_trans", [False, True])
def test_emit_of_a_parsed_state_copies_nothing_state_sized(v_trans):
    ks, vs = _canonical(F16, 8, 4096, 128, 2)
    blob = _pack(F16, ks, vs, v_trans)
    st = ggml_state.parse(blob, 8, 128)

    def drain():
        for part in ggml_state.emit_parts(st):
            del part  # a streaming consumer (f.writelines) keeps nothing

    assert _peak(drain) < len(blob) // 10
    assert ggml_state.emit(st) == blob


@pytest.mark.parametrize("v_trans", [False, True])
def test_emit_copies_a_fresh_tensor_once(v_trans):
    ks, vs = _canonical(F16, 8, 4096, 128, 2)
    st = _fresh_state(F16, ks, vs, v_trans)
    one_tensor = ks[0].nbytes

    def drain():
        for part in ggml_state.emit_parts(st):
            del part

    # the transposed copy the layout needs, and nothing else (astype and tobytes each added one)
    assert _peak(drain) < one_tensor * 1.5


@pytest.mark.parametrize(("h", "s", "d"), [(4, 8193, 64), (128, 3, 4096)])
def test_emit_streams_large_head_major_tensors_in_bounded_parts(h, s, d):
    ks, vs = _canonical(F16, h, s, d, 1)
    st = _fresh_state(F16, ks, vs, False)
    parts = list(ggml_state.emit_parts(st))
    assert b"".join(parts) == _pack(F16, ks, vs, False)
    assert max(map(len, parts)) <= 1 << 20


@pytest.mark.parametrize("v_trans", [False, True])
def test_wire_frames_of_a_parsed_state_equal_frames_of_an_eager_copy(v_trans):
    """Lazy views must not change a single byte on the wire."""
    h, s, d = 2, 300, 64
    ks, vs = _canonical(F16, h, s, d, 2)
    lazy = ggml_state.parse(_pack(F16, ks, vs, v_trans), h, d)
    eager = _fresh_state(F16, ks, vs, v_trans)

    def frames(st):
        out = []
        kfmt, vfmt = wire.format_of(st.k[0]), wire.format_of(st.v[0])
        desc = wire.Descriptor("t", 2, h, d, d, "split_half", 1e4, s, 0, kfmt, vfmt)
        w = wire.Writer(wire.collect(out), desc)
        for i, (k, v) in enumerate(zip(st.k, st.v, strict=True)):
            w.layer(i, k, v, 100)
        w.end()
        return b"".join(out)

    assert frames(lazy) == frames(eager)
