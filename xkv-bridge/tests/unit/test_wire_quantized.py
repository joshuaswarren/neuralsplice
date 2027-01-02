"""OECP-1.0 XKV1 quantized KV framing, including the split socket receive path."""

import json
import zlib
from dataclasses import replace

import numpy as np
import pytest

from xkv import wire
from xkv.tensor import Q8_0


def _desc():
    q8 = wire.TensorFormat(Q8_0)
    q4 = wire.TensorFormat("mlx_affine", group_size=32, bits=4, scale_dtype="f16")
    return wire.Descriptor("mixed", 1, 2, 32, 32, "split_half", 1e4, 1, 0, q8, q4,
                           prefix_hash="shared", tail_offset_tokens=1)


def _quantized_frames():
    # Two signed GGML blocks for K; packed int4, scale and bias per head for V.
    k = (b"\x00\x38" + b"\xfe" * 32) * 2
    v = b"\x21" * 32 + b"\x00\x40" * 2 + b"\x00\xbc" * 2
    frames = []
    w = wire.Writer(wire.collect(frames), _desc())
    for which, data in enumerate((k, v)):
        w._frame(wire.CHUNK_FRAME, wire.CHUNK.pack(0, which, 0, 0, 0, 1), data)
    w.end()
    return frames


def test_int8_k_int4_v_exact_bytes_and_values():
    frames = _quantized_frames()
    seq = wire.read(b"".join(frames))
    np.testing.assert_array_equal(seq.k[0].decode(), -np.ones((2, 1, 32)))
    np.testing.assert_array_equal(seq.v[0].decode(), np.tile([1, 3], (2, 1, 16)))
    out = []
    w = wire.Writer(wire.collect(out), seq.desc)
    w.layer(0, seq.k[0], seq.v[0], 1)
    w.end()
    assert out == frames


@pytest.mark.parametrize("which", [wire.K, wire.V])
@pytest.mark.parametrize("delta", [-1, 1])
def test_quantized_chunk_requires_exact_plane_size_even_with_good_crc(which, delta):
    frames = _quantized_frames()
    i = 1 + which
    body = frames[i][wire.FRAME.size:]
    frames[i] = b"".join(wire.frame(wire.CHUNK_FRAME, i, (body[:-1] if delta < 0 else body + b"\0",)))
    cache = {}
    with pytest.raises(ValueError, match="corrupt"):
        wire.read(b"".join(frames), cache)
    assert not cache


@pytest.mark.parametrize("field", [{"bits": 4}, {"group_size": 32}, {"scale_dtype": "f16"}, {"dim_order": "unknown"}])
def test_q8_rejects_contradictory_format_in_layer_override(field):
    desc = json.loads(_quantized_frames()[0][wire.FRAME.size:])
    desc["layer_formats"] = [{"k": {"encoding": Q8_0, **field}}]
    with pytest.raises(ValueError):
        wire.Descriptor.from_json(json.dumps(desc).encode())


@pytest.mark.parametrize("offset", [0, 8, -1])
def test_split_quantized_receive_validates_header_before_returning_targets(offset):
    desc, k, *_ = _quantized_frames()
    reader = wire.Reader()
    reader.push(desc[:wire.FRAME.size], desc[wire.FRAME.size:])
    hdr = bytearray(k[:wire.FRAME.size])
    head = k[wire.FRAME.size:wire.FRAME.size + wire.CHUNK.size]
    if offset == -1:
        head = head[:-1]
    else:
        hdr[offset] ^= 1
    with pytest.raises(ValueError, match="corrupt"):
        reader.chunk_targets(bytes(hdr), head)


@pytest.mark.parametrize("fault", ["none", "short", "bit-flip"])
def test_split_crc_must_cover_every_declared_byte(fault):
    desc, k, v, end = _quantized_frames()
    reader = wire.Reader()
    reader.push(desc[:wire.FRAME.size], desc[wire.FRAME.size:])
    payload = k[wire.FRAME.size:]
    head = payload[:wire.CHUNK.size]
    crc = zlib.crc32(head if fault == "short" else payload)
    hdr = wire.FRAME.pack(wire.MAGIC, wire.CHUNK_FRAME, 0, 0, 1, crc, len(payload))
    targets = reader.chunk_targets(hdr, head)
    offset = len(head)
    for target in targets:
        target[:] = payload[offset:offset + len(target)]
        offset += len(target)
    if fault == "none":
        reader.commit_chunk(hdr, head, targets)
        assert reader.push(v[:wire.FRAME.size], v[wire.FRAME.size:]) == 0
        reader.push(end, b"")
        np.testing.assert_array_equal(reader.finish().k[0].decode(), -np.ones((2, 1, 32)))
    else:
        if fault == "bit-flip":
            targets[-1][-1] ^= 1
        with pytest.raises(ValueError, match="corrupt XKV frame 1"):
            reader.commit_chunk(hdr, head, [] if fault == "short" else targets)


@pytest.mark.parametrize("offset", [wire.FRAME.size + 5, -1])
def test_crc_failure_never_publishes_prefix(offset):
    frames = _quantized_frames()
    v = bytearray(frames[2])
    v[offset] ^= 1
    frames[2] = bytes(v)
    cache = {}
    with pytest.raises(ValueError, match="corrupt XKV frame 2"):
        wire.read(b"".join(frames), prefix_cache=cache)
    assert not cache


def test_bad_crc_or_missing_quantized_chunks_do_not_allocate_slots():
    class NoSlots:
        def acquire(self, shape, dtype):
            pytest.fail(f"allocated {shape} {dtype} for an invalid stream")

    desc, k, *_ = _quantized_frames()
    bad = bytearray(k)
    bad[-1] ^= 1
    with pytest.raises(ValueError, match="corrupt XKV frame 1"):
        wire.read(desc + bad, pool=NoSlots())
    with pytest.raises(ValueError, match=r"gap|cover"):
        wire.read(desc + b"".join(wire.frame(wire.END, 1, ())), pool=NoSlots())


def test_quantized_header_bounds_before_reading_payload():
    desc = replace(_desc(), n_head_kv=8, head_dim=128, head_dim_v=128, n_tokens=262144)
    r = wire.Reader()
    r.push(*wire.frame(wire.DESCRIPTOR, 0, (desc.to_json(),)))
    assert r.payload_len(wire.FRAME.pack(wire.MAGIC, wire.CHUNK_FRAME, 0, 0, 1, 0, 256 << 20)) == 256 << 20
    with pytest.raises(ValueError, match="corrupt"):
        r.payload_len(wire.FRAME.pack(wire.MAGIC, wire.CHUNK_FRAME, 0, 0, 1, 0, (256 << 20) + 1))
    with pytest.raises(ValueError, match="TOKENS"):
        r.payload_len(wire.FRAME.pack(wire.MAGIC, wire.TOKENS, 0, 0, 1, 0, 4 * desc.n_tokens + 4))
    with pytest.raises(ValueError, match="corrupt"):
        r.payload_len(b"XKV1")
    with pytest.raises(ValueError, match="corrupt"):
        r.payload_len(wire.FRAME.pack(wire.MAGIC, wire.STATE, 0, 0, 1, 0, 16))


def test_quantized_frame_count_bound(monkeypatch):
    frames = _quantized_frames()
    monkeypatch.setattr(wire, "MAX_FRAMES", len(frames))
    assert wire.read(b"".join(frames)).desc == _desc()
    monkeypatch.setattr(wire, "MAX_FRAMES", len(frames) - 1)
    with pytest.raises(ValueError, match="corrupt XKV frame 3"):
        wire.read(b"".join(frames))


@pytest.mark.parametrize("changes", [
    {"n_layer": 4097}, {"n_tokens": (1 << 24) + 1}, {"n_head_kv": 1 << 20},
    {"head_dim": 1 << 32}, {"state_layers": [1], "state_shapes": {"conv": [1 << 32, 1 << 32]}},
])
def test_quantized_descriptor_bounds_before_slot_allocation(changes):
    desc = replace(_desc(), **changes)
    with pytest.raises(ValueError):
        wire.Reader().push(*wire.frame(wire.DESCRIPTOR, 0, (desc.to_json(),)))
