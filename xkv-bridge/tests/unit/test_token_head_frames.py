"""XKV1 per-token-head frames, against independently packed vLLM-style cache rows."""

import struct
import zlib
from dataclasses import replace

import numpy as np
import pytest

from xkv import wire
from xkv.tensor import EncodedTensor, encode

K8, V4 = "int8_per_token_head", "int4_per_token_head"
H, T, DK, DV = 3, 7, 8, 16
DESC = wire.Descriptor("mixed", 1, H, DK, DV, "split_half", 1e4, T, 0, wire.TensorFormat(K8), wire.TensorFormat(V4))


def _cache():
    # Physical token-major slots, K | K scale | V | V scale+zp. No float round trip.
    slots = np.empty((T, H, DK + DV // 2 + 8), "u1")
    for t in range(T):
        for h in range(H):
            i = t * H + h
            row = struct.pack("<8bI", -128, -127, -1, 0, 1, i, 126, 127, 0x3F000001 + i)
            row += bytes(((j + i) % 16 | ((j + i + 1) % 16) << 4) for j in range(0, DV, 2))
            row += struct.pack("<I", 0x3E800000 + i * 16 + i % 16)
            slots[t, h] = np.frombuffer(row, "u1")
    rows = slots.transpose(1, 0, 2)
    return (EncodedTensor(K8, (H, T, DK), data={"rows": rows[..., :DK + 4]}),
            EncodedTensor(V4, (H, T, DV), data={"rows": rows[..., DK + 4:]}))


def _frames(k, v, chunk, desc=DESC):
    out = []
    w = wire.Writer(wire.collect(out), desc)
    w.tokens(range(T))
    w.layer(0, k, v, chunk)
    w.end()
    return out


@pytest.mark.parametrize("chunk", [1, 3, T])
def test_raw_cache_round_trip_is_bit_exact(chunk):
    k, v = _cache()
    frames = _frames(k, v, chunk)
    for seq, frame in enumerate(frames[2:-1], 2):
        which = seq % 2
        start = (seq - 2) // 2 * chunk
        count = min(chunk, T - start)
        payload = struct.pack("<IBBHII", 0, which, 0, 0, start, count)
        payload += (k, v)[which].data["rows"][:, start:start + count].tobytes()
        assert frame == struct.pack("<4sBBHIIQ", b"XKV1", 3, 0, 0, seq, zlib.crc32(payload), len(payload)) + payload
    got = wire.read(b"".join(frames))
    assert got.desc == DESC and got.tokens.tolist() == list(range(T))
    assert _frames(got.k[0], got.v[0], chunk) == frames
    for original, received in ((k, got.k[0]), (v, got.v[0])):
        assert received.shape == original.shape
        assert received.data["rows"].tobytes() == original.data["rows"].tobytes()
    i = np.arange(H * T, dtype="<u4").reshape(T, H).T[..., None]
    k_expected = k.data["rows"][..., :DK].view("i1") * (0x3F000001 + i).view("<f4")
    codes = (np.arange(DV, dtype=np.uint32) + i) % 16
    v_expected = (codes.astype("f4") - (i % 16).astype("f4")) * (0x3E800000 + i * 16).view("<f4")
    assert got.k[0].decode().tobytes() == k_expected.tobytes()
    assert got.v[0].decode().tobytes() == v_expected.tobytes()


def test_every_code_byte_and_zero_point_survives_a_128_wide_head():
    # 16 rows cover all 16 zero points and every packed byte, including 0x80 and 0xff.
    desc = replace(DESC, n_head_kv=2, n_tokens=8, head_dim=128, head_dim_v=128)
    words = np.arange(16, dtype="<u4").reshape(2, 8, 1) + np.uint32(0x3F800000)
    frames = []
    w = wire.Writer(wire.collect(frames), desc)
    tensors = []
    for encoding, width in ((K8, 128), (V4, 64)):
        rows = np.empty((2, 8, width + 4), "u1")
        rows[..., :-4] = np.arange(16 * width, dtype="u1").reshape(2, 8, width)
        rows[..., -4:].view("<u4")[:] = words
        tensors.append(EncodedTensor(encoding, (2, 8, 128), data={"rows": rows}))
    w.layer(0, *tensors, tokens_per_chunk=3)
    w.end()
    got = wire.read(b"".join(frames))
    for original, received in zip(tensors, (got.k[0], got.v[0]), strict=True):
        assert original.data["rows"].tobytes() == received.data["rows"].tobytes()
    expected = [nibble - i for i in range(16) for byte in range(i * 64, (i + 1) * 64)
                for nibble in (byte % 16, (byte // 16) % 16)]
    assert got.v[0].decode().ravel().tolist() == expected


def test_encode_golden_bytes_including_ties_and_zero_heads():
    k = encode(np.array([[[-127, -1.5, 0.5, 127], [0] * 4]]), K8)
    v = encode(np.array([[[-3, -2.5, 11, 12], [0] * 4]]), V4)
    assert k.data["rows"].tobytes() == struct.pack("<4bf4bf", -127, -2, 1, 127, 1, 0, 0, 0, 0, 1e-6)
    assert v.data["rows"].tobytes() == struct.pack("<BBIHI", 0x10, 0xFE, 0x3F800003, 0, 0x358637B0)
    assert v.decode().tolist() == [[[-3, -2, 11, 12], [0] * 4]]


def test_nonunit_scales_and_positive_only_range():
    v = encode(np.array([[[-6, -4, 0, 24], [2, 4, 6, 30]]]), V4)
    assert v.data["rows"].tobytes() == (
        struct.pack("<BBI", 0x10, 0xF3, 0x40000003) + struct.pack("<BBI", 0x21, 0xF3, 0x40000000)
    )


def test_split_receive_unaligned_rows_and_independent_scales():
    x = np.array([[[0, 30], [-60, 0]], [[0, 15], [-15, 0]]], dtype=np.float32)
    k = encode(x * 127, K8)
    v = encode(x, V4)
    assert v.data["rows"].tobytes() == b"".join(
        struct.pack("<BI", 0xF0, word) for word in (0x40000000, 0x4080000F, 0x3F800000, 0x3F80000F)
    )
    frames = []
    w = wire.Writer(wire.collect(frames), replace(DESC, n_head_kv=2, n_tokens=2, head_dim=2, head_dim_v=2))
    for start in (1, 0):
        for which, tensor in enumerate((k, v)):
            w.chunk(0, which, start, wire.slice_tokens(tensor, start, start + 1))
    w.end()
    reader = wire.Reader()
    for frame in frames:
        header, body = frame[:24], frame[24:]
        if header[4] != wire.CHUNK_FRAME:
            reader.push(header, body)
            continue
        head = body[:16]
        targets = reader.chunk_targets(header, head)
        offset = len(head)
        for target in targets:
            target[:] = body[offset:offset + len(target)]
            offset += len(target)
        assert offset == len(body)
        reader.commit_chunk(header, head, targets)
    seq = reader.finish()
    assert seq.k[0].decode().tobytes() == (x * 127).tobytes()
    assert seq.v[0].decode().tobytes() == x.tobytes()


@pytest.mark.parametrize("encoding", [K8, V4])
def test_reject_nonfinite_or_transformed_quantizer_input(encoding):
    with pytest.raises(ValueError, match="finite"):
        encode(np.array([[[np.inf, 0]]]), encoding)
    with pytest.raises(ValueError, match="HF"):
        encode(np.zeros((1, 1, 2)), encoding, hadamard=2)


def test_prefix_hit_keeps_each_tokens_scale_bits():
    cache = {}
    desc = replace(DESC, prefix_hash="mixed", tail_offset_tokens=3)
    k, v = _cache()
    full = _frames(k, v, 2, desc)
    wire.read(b"".join(full), prefix_cache=cache)
    tail = _frames(k, v, 2, replace(desc, extra={"prefix_hit": True}))
    assert wire.CHUNK.unpack_from(tail[2], wire.FRAME.size)[4] == 3
    got = wire.read(b"".join(tail), prefix_cache=cache)
    assert _frames(got.k[0], got.v[0], 2, desc) == full


def test_corrupt_zero_point_or_missing_scale_rejected():
    frames = _frames(*_cache(), 3)
    broken = bytearray(frames[3])
    broken[-4] ^= 1
    for bad in (broken, b"".join(wire.frame(wire.CHUNK_FRAME, 3, [frames[3][24:-4]]))):
        with pytest.raises(ValueError, match="corrupt XKV frame 3"):
            wire.read(b"".join([*frames[:3], bad, *frames[4:]]))


@pytest.mark.parametrize("fmt", [wire.TensorFormat(V4, bits=8), wire.TensorFormat(K8, scale_dtype="f16"),
                                 wire.TensorFormat(V4, group_size=8), wire.TensorFormat(K8, dim_order="unknown")])
def test_reject_conflicting_layer_metadata(fmt):
    desc = replace(DESC, layer_formats=[wire.LayerFormats(v=fmt)])
    with pytest.raises(ValueError):
        wire.Descriptor.from_json(desc.to_json())


def test_odd_int4_row_cannot_borrow_a_nibble_from_the_next_token():
    with pytest.raises(ValueError, match="even"):
        wire.Descriptor.from_json(replace(DESC, head_dim_v=3).to_json())
    with pytest.raises(ValueError, match="even"):
        encode(np.zeros((1, 2, 3)), V4)


def test_writer_checks_logical_row_geometry_even_if_byte_count_matches():
    k, v = _cache()
    # A different H and D can give the same number of bytes.
    with pytest.raises(ValueError, match="shape"):
        _frames(k, v, 2, replace(DESC, n_head_kv=1, head_dim=32, head_dim_v=64))


@pytest.mark.parametrize("bad", [np.zeros((H, T, 11), "u1"), np.zeros((H, T, 12), "u2")])
def test_writer_refuses_malformed_raw_rows(bad):
    k, v = _cache()
    v.data["rows"] = bad
    with pytest.raises(ValueError, match="rows"):
        _frames(k, v, 2)
