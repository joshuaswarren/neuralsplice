"""Parity for the hoisted layer emitter and zero-copy Q8_0 chunk parts.

Every reference stream here is assembled from independent per-chunk loops —
struct packing plus q8_0_pack / per-head ascontiguousarray — so a regression in
Writer.layer's shared emitter or in codecs.q8_0_record_span cannot hide behind
shared code."""

import zlib

import numpy as np
import pytest

from xkv import codecs, wire
from xkv.tensor import BF16, F8E4M3, F16, Q8_0, EncodedTensor, encode, q8_0_to_mlx_affine

H, S, D, L = 3, 37, 64, 2
CHUNK = 8


def _desc(fmt: wire.TensorFormat) -> wire.Descriptor:
    return wire.Descriptor("framing", L, H, D, D, "split_half", 1e4, S, 0, fmt, fmt, next_token=7)


def _q8_record_backed(n=S, heads=H, dim=D, seed=5):
    """A Q8_0 EncodedTensor whose d/qs are the fields of one packed record array —
    the layout the wire reader and the page pool hand back out."""
    rec = np.empty((heads, n, dim // codecs.QK8_0), codecs.Q8_0_BLOCK)
    rng = np.random.default_rng(seed)
    rec["d"] = rng.random(rec.shape, dtype=np.float32).astype("<f2")
    rec["qs"] = rng.integers(-128, 128, (*rec.shape, codecs.QK8_0), dtype=np.int8)
    return rec, EncodedTensor(Q8_0, (heads, n, dim), data={"d": rec["d"], "qs": rec["qs"]})


def _pb(p) -> bytes:
    return np.ascontiguousarray(p).tobytes() if isinstance(p, np.ndarray) else bytes(memoryview(p))


def _ref_frame(ftype, seq, parts):
    """wire.frame re-derived locally: same struct, same CRC, over joined parts."""
    payload = b"".join(_pb(p) for p in parts)
    return wire.FRAME.pack(wire.MAGIC, ftype, 0, 0, seq, zlib.crc32(payload), len(payload)) + payload


def _ref_stream(desc, ks, vs, chunk):
    """The byte stream Writer.layer must emit, built chunk-by-chunk the long way."""
    out = [_ref_frame(wire.DESCRIPTOR, 0, [desc.to_json()])]
    out.append(_ref_frame(wire.TOKENS, 1, [np.arange(desc.n_tokens, dtype="<u4")]))
    seq = 2
    first = desc.first_token
    for layer in range(desc.n_layer):
        for a in range(desc.wire_start, ks[layer].shape[1], chunk):
            b = min(a + chunk, ks[layer].shape[1])
            for which, t in enumerate((ks[layer], vs[layer])):
                head = wire.CHUNK.pack(layer, which, 0, 0, first(layer) + a, b - a)
                sl = wire.slice_tokens(t, a, b)
                e = t.encoding
                if e == Q8_0:
                    parts = [codecs.q8_0_pack(sl.data["d"], sl.data["qs"])]
                elif e == F8E4M3:
                    x = [np.ascontiguousarray(sl.data["x"][i]) for i in range(H)]
                    parts = [np.ascontiguousarray(sl.data["scale"], "<f4"), *x]
                elif e == wire.MLX_AFFINE:
                    parts = [np.ascontiguousarray(sl.data[p][i]) for p in ("wq", "scales", "biases") for i in range(H)]
                else:
                    parts = [np.ascontiguousarray(sl.data["x"][i], dtype={"f32": "<f4", "f16": "<f2", "bf16": "<u2"}[e])
                             for i in range(H)]
                out.append(_ref_frame(wire.CHUNK_FRAME, seq, [head, *parts]))
                seq += 1
    out.append(_ref_frame(wire.END, seq, []))
    return b"".join(out)


def _emit(desc, ks, vs, chunk=CHUNK):
    frames: list[bytes] = []
    w = wire.Writer(wire.collect(frames), desc)
    w.tokens(np.arange(desc.n_tokens, dtype=np.uint32))
    for layer in range(desc.n_layer):
        w.layer(layer, ks[layer], vs[layer], chunk)
    w.end()
    return b"".join(frames)


# ------------------------------------------------------------------ record span


def test_q8_0_record_span_accepts_fields_and_token_slices():
    rec, _ = _q8_record_backed()
    span = codecs.q8_0_record_span(rec["d"], rec["qs"])
    assert span is not None and span[0] is rec and span[1] == 0
    for a, b in ((0, S), (3, 11), (S - 1, S)):
        span = codecs.q8_0_record_span(rec["d"][:, a:b], rec["qs"][:, a:b])
        assert span is not None and span[0] is rec and span[1] == a


def test_q8_0_record_span_refuses_split_and_strided_views():
    rec, _ = _q8_record_backed()
    d, qs = codecs.q8_0_quantize(np.random.default_rng(1).standard_normal((H, S, D)).astype(np.float32))
    assert codecs.q8_0_record_span(d, qs) is None                      # separate arrays
    assert codecs.q8_0_record_span(rec["d"][1:], rec["qs"][1:]) is None  # head-sliced
    assert codecs.q8_0_record_span(rec["d"], qs) is None               # different bases
    inner = np.empty((H, S + 4, D // codecs.QK8_0), codecs.Q8_0_BLOCK)  # token-padded parent
    span = codecs.q8_0_record_span(inner["d"][:, 2:S + 2], inner["qs"][:, 2:S + 2])
    assert span is not None and span[0] is inner and span[1] == 2
    nc = np.empty((H, S, D // codecs.QK8_0), codecs.Q8_0_BLOCK)[::2]    # non-contiguous
    assert codecs.q8_0_record_span(nc["d"], nc["qs"]) is None


# ------------------------------------------------------------------ emit parity


@pytest.mark.parametrize("enc,make", [
    (wire.F32, lambda s: EncodedTensor(wire.F32, (H, S, D), data={
        "x": np.random.default_rng(s).standard_normal((H, S, D)).astype(">f4")})),
    (F16, lambda s: encode(np.random.default_rng(s).standard_normal((H, S, D)).astype(np.float32), F16)),
    (BF16, lambda s: encode(np.random.default_rng(s).standard_normal((H, S, D)).astype(np.float32), BF16)),
    (F8E4M3, lambda s: encode(np.random.default_rng(s).standard_normal((H, S, D)).astype(np.float32),
                              F8E4M3, scale=np.linspace(0.25, 2.0, H, dtype=np.float32))),
])
def test_layer_emit_is_byte_identical_to_reference(enc, make):
    fmt = wire.TensorFormat(enc)
    ks = [make(100 + i) for i in range(L)]
    vs = [make(200 + i) for i in range(L)]
    desc = _desc(fmt)
    assert _emit(desc, ks, vs) == _ref_stream(desc, ks, vs, CHUNK)
    assert _emit(desc, ks, vs, S) == _ref_stream(desc, ks, vs, S)


@pytest.mark.parametrize("stop, buffers", [(S, 1), (S - 1, H)])
def test_chunk_keeps_contiguous_heads_together_without_copying(stop, buffers):
    bits = np.random.default_rng(42).integers(0, 65536, (H, S, D), dtype="<u2")
    x = bits[:, :stop].view("<f2")
    frames = []
    writer = wire.Writer(frames.append, _desc(wire.TensorFormat(F16)))
    writer.chunk(0, wire.K, 0, EncodedTensor(F16, x.shape, data={"x": x}))

    head = wire.CHUNK.pack(0, wire.K, 0, 0, 0, stop)
    assert b"".join(frames[-1]) == _ref_frame(wire.CHUNK_FRAME, 1, [head, bits[:, :stop]])
    parts = frames[-1][2:]
    assert len(parts) == buffers
    assert all(np.shares_memory(p, bits) for p in parts)


def test_layer_emit_q8_0_record_backed_is_byte_identical_and_copy_free():
    recs = []
    ks, vs = [], []
    for i in range(L):
        rec_k, k = _q8_record_backed(seed=11 + i)
        rec_v, v = _q8_record_backed(seed=31 + i)
        recs += [rec_k, rec_v]
        ks.append(k)
        vs.append(v)
    desc = _desc(wire.TensorFormat(Q8_0))
    assert _emit(desc, ks, vs) == _ref_stream(desc, ks, vs, CHUNK)
    # The emitter's parts are views into the packed records, not packed copies.
    fn = wire._parts_fn(ks[0])
    for part in fn(0, CHUNK):
        assert np.shares_memory(part, recs[0])


def test_layer_emit_mlx_affine_and_q8_split_byte_parity():
    fmt_affine = wire.TensorFormat("mlx_affine", group_size=32, bits=8, scale_dtype="f16")
    ks_a = [q8_0_to_mlx_affine(encode(np.random.default_rng(s).standard_normal((H, S, D)).astype(np.float32), Q8_0), "f16")
            for s in range(L)]
    vs_a = [q8_0_to_mlx_affine(encode(np.random.default_rng(s).standard_normal((H, S, D)).astype(np.float32), Q8_0), "f16")
            for s in range(10, 10 + L)]
    desc_a = _desc(fmt_affine)
    assert _emit(desc_a, ks_a, vs_a) == _ref_stream(desc_a, ks_a, vs_a, CHUNK)
    assert _emit(desc_a, ks_a, vs_a, S) == _ref_stream(desc_a, ks_a, vs_a, S)
    ks_q = [encode(np.random.default_rng(s).standard_normal((H, S, D)).astype(np.float32), Q8_0) for s in range(L)]
    vs_q = [encode(np.random.default_rng(s).standard_normal((H, S, D)).astype(np.float32), Q8_0) for s in range(20, 20 + L)]
    desc_q = _desc(wire.TensorFormat(Q8_0))
    assert _emit(desc_q, ks_q, vs_q) == _ref_stream(desc_q, ks_q, vs_q, CHUNK)


def test_chunk_api_unchanged_and_layers_still_validate():
    rec, t = _q8_record_backed()
    desc = _desc(wire.TensorFormat(Q8_0))
    frames: list[bytes] = []
    w = wire.Writer(wire.collect(frames), desc)
    w.tokens(np.arange(S, dtype=np.uint32))
    sl = wire.slice_tokens(t, 2, 10)
    w.chunk(0, wire.K, 2, sl)
    # The frame is header + head + packed bytes identical to the old pack path.
    joined = frames[2]
    head = wire.CHUNK.pack(0, wire.K, 0, 0, 2, 8)
    want = head + codecs.q8_0_pack(sl.data["d"], sl.data["qs"])
    assert zlib.crc32(want) == wire.FRAME.unpack(joined[: wire.FRAME.size])[5]
    assert joined[wire.FRAME.size:] == want
    w2 = wire.Writer(wire.collect([]), desc)
    w2.tokens(np.arange(S, dtype=np.uint32))
    bad = encode(np.random.default_rng(2).standard_normal((H, S, D)).astype(np.float32), F16)
    with pytest.raises(ValueError, match="does not match"):
        w2.layer(0, bad, bad, CHUNK)


def test_chunked_record_backed_roundtrip_is_exact():
    ks, vs = [], []
    for i in range(L):
        _, k = _q8_record_backed(seed=51 + i)
        _, v = _q8_record_backed(seed=71 + i)
        ks.append(k)
        vs.append(v)
    desc = _desc(wire.TensorFormat(Q8_0))
    seq = wire.read(_emit(desc, ks, vs, chunk=5))
    for a, b in zip(ks + vs, seq.k + seq.v, strict=True):
        assert np.array_equal(a.data["d"], b.data["d"])
        assert np.array_equal(a.data["qs"], b.data["qs"])


def test_push_single_crc_still_detects_corruption():
    ks = [encode(np.random.default_rng(3).standard_normal((H, S, D)).astype(np.float32), BF16) for _ in range(L)]
    vs = [encode(np.random.default_rng(4).standard_normal((H, S, D)).astype(np.float32), BF16) for _ in range(L)]
    desc = _desc(wire.TensorFormat(BF16))
    frames: list[bytes] = []
    w = wire.Writer(wire.collect(frames), desc)
    w.tokens(np.arange(desc.n_tokens, dtype=np.uint32))
    for layer in range(desc.n_layer):
        w.layer(layer, ks[layer], vs[layer], CHUNK)
    w.end()
    # Flip one byte inside the first chunk's tensor payload (past head + chunk head).
    bad = bytearray(frames[2])
    bad[wire.FRAME.size + wire.CHUNK.size + 5] ^= 1
    frames[2] = bytes(bad)
    with pytest.raises(ValueError, match="corrupt"):
        wire.read(b"".join(frames))
    # And inside the head itself: a flipped token_count also trips validation/CRC.
    bad = bytearray(frames[2])
    bad[wire.FRAME.size + wire.CHUNK.size - 1] ^= 1
    frames[2] = bytes(bad)
    with pytest.raises(ValueError):
        wire.read(b"".join(frames))
