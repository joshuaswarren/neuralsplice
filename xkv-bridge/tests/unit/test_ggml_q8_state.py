"""Q8_0 llama.cpp row order, XKV head order, and raw block identity."""

import mmap
import struct

import numpy as np
import pytest

from xkv import codecs, rope, wire
from xkv.engines import ggml_state
from xkv.tensor import Q8_0, EncodedTensor


def _fixture(h, s):
    rng = np.random.default_rng(713)

    def tensor(width, order, rotation):
        shape = (h, s, width // 32)
        # Include signed zero, subnormals, and NaN payloads. This is a byte
        # reordering test, not a numeric quantization test.
        palette = np.array([0x0000, 0x8000, 0x0001, 0x3C00, 0xFC00, 0x7D01, 0xFE17], dtype="<u2")
        d = rng.choice(palette, size=shape).astype("<u2", copy=False).view("<f2")
        qs = rng.integers(-128, 128, size=(*shape, 32), dtype=np.int8)
        return EncodedTensor(Q8_0, (h, s, width), order, rotation, {"d": d, "qs": qs})

    return ggml_state.GgmlSeqState(
        0, np.arange(19, 19 + s, dtype=np.int32), False, 64, 32,
        [tensor(64, rope.GGML_LLAMA_PERMUTED, 64) for _ in range(2)],
        [tensor(96, rope.HF, 32) for _ in range(2)],
    )


def _reference(st):
    """Independent token/head/block loop; no production packing helpers."""
    n = len(st.positions)
    out = bytearray(struct.pack("<IiII", 0xAF143CD8, st.seq_id, 1, n))
    for p in st.positions:
        out.extend(struct.pack("<iIi", p, 1, st.seq_id))
    out.extend(struct.pack("<IIII", 0, len(st.k), st.n_rot_k, st.n_rot_v))
    for t in (*st.k, *st.v):
        h, _, width = t.shape
        out.extend(struct.pack("<iQ", 8, h * (width // 32) * 34))
        bits = t.data["d"].view("<u2")
        for i in range(n):
            for j in range(h):
                for b in range(width // 32):
                    out.extend(struct.pack("<H", bits[j, i, b]))
                    out.extend(t.data["qs"][j, i, b].tobytes())
    return bytes(out)


def _frames(st):
    h, s, dk = st.k[0].shape
    dv = st.v[0].shape[-1]
    desc = wire.Descriptor(
        "q8", len(st.k), h, dk, dv, "split_half", 1e4, s, int(st.positions[0]),
        wire.format_of(st.k[0]), wire.format_of(st.v[0]),
    )
    out = []
    writer = wire.Writer(wire.collect(out), desc)
    writer.tokens(np.arange(s, dtype=np.uint32))
    for i, (k, v) in enumerate(zip(st.k, st.v, strict=True)):
        writer.layer(i, k, v, tokens_per_chunk=7)
    writer.end()
    return b"".join(out)


@pytest.mark.parametrize(("h", "s"), [(1, 1), (1, 25), (3, 1), (3, 25)])
def test_q8_mmap_views_and_wire_roundtrip(h, s, tmp_path):
    source = _fixture(h, s)
    expected = _reference(source)
    state_path = tmp_path / "state"
    state_path.write_bytes(expected)
    with state_path.open("rb") as f:
        mapped = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    st = ggml_state.parse(mapped, h, 64, head_dim_v=96, k_dim_order=rope.GGML_LLAMA_PERMUTED)
    np.testing.assert_array_equal(st.positions, source.positions)
    raw = np.frombuffer(mapped, dtype=np.uint8)
    for got, want in zip((*st.k, *st.v), (*source.k, *source.v), strict=True):
        assert (got.shape, got.encoding, got.dim_order, got.hadamard) == (
            want.shape, want.encoding, want.dim_order, want.hadamard,
        )
        for field, dtype in (("d", "<u2"), ("qs", "i1")):
            a = got.data[field]
            assert np.shares_memory(a, raw)
            assert not a.flags.writeable
            np.testing.assert_array_equal(a.view(dtype), want.data[field].view(dtype))
    del mapped, raw, a  # only the EncodedTensors now keep the mmap alive

    framed = _frames(st)
    assert framed == _frames(source)
    assert ggml_state.emit(st) == expected

    seq = wire.read(framed)
    for t in (*seq.k, *seq.v):
        assert codecs.q8_0_records(t.data["d"], t.data["qs"]) is not None
    received = ggml_state.GgmlSeqState(0, source.positions, False, 64, 32, seq.k, seq.v)
    # Head-major packed receive -> token-major llama.cpp state.
    assert ggml_state.emit(received) == expected


@pytest.mark.parametrize(("a", "b"), [(3, 20), (7, 7)])
def test_q8_emit_sliced_packed_and_separate_fields(a, b):
    source = _fixture(3, 25)
    seq = wire.read(_frames(source))

    def sliced(ks, vs):
        return ggml_state.GgmlSeqState(
            0, source.positions[a:b], False, 64, 32,
            [wire.slice_tokens(t, a, b) for t in ks], [wire.slice_tokens(t, a, b) for t in vs],
        )

    expected = sliced(source.k, source.v)
    received = sliced(seq.k, seq.v)
    assert ggml_state.emit(expected) == _reference(expected)
    assert ggml_state.emit(received) == _reference(expected)
