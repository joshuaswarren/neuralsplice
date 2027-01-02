"""XKV v1 framing: DESCRIPTOR, TOKENS, STATE..., CHUNK... , END. See SPEC.md."""

from __future__ import annotations

import hashlib
import math
import struct
import zlib
from collections import abc
from dataclasses import dataclass, field, replace

import numpy as np

from . import codecs
from .desc import FRAME, MAX_DESCRIPTOR_BYTES, STATE_HEAD, STATE_KINDS, Descriptor, TensorFormat
from .desc import LayerFormats as LayerFormats
from .tensor import BF16, F8E4M3, F16, F32, MLX_AFFINE, Q8_0, EncodedTensor

MAGIC = b"XKV1"
CHUNK = struct.Struct("<IBBHII")  # layer, tensor, reserved, reserved, token_start, token_count
DESCRIPTOR, TOKENS, CHUNK_FRAME, END, STATE = 1, 2, 3, 4, 5
MAX_FRAME_BYTES = 256 << 20
MAX_FRAMES = 262_144
# SandRunes buffers up to 512 MiB per stream. Streaming XKV can span many such tensors.
MAX_TENSOR_BYTES = 512 << 20
K, V, INDEX = 0, 1, 2

_ELEM_BYTES = {F32: 4, F16: 2, BF16: 2, F8E4M3: 1}
_ELEM_DTYPE = {F32: "<f4", F16: "<f2", BF16: "<u2", F8E4M3: "u1"}
_SCALE_DTYPE = {"f16": "<f2", "f32": "<f4", "bf16": "<u2"}


def payload_bytes(fmt: TensorFormat, h: int, t: int, d: int) -> int:
    """Exact data bytes of one chunk (excluding frame and chunk headers)."""
    n = h * t * d
    if fmt.encoding in _ELEM_BYTES:
        return n * _ELEM_BYTES[fmt.encoding] + (4 * h if fmt.encoding == F8E4M3 else 0)
    if fmt.encoding == Q8_0:
        return n // codecs.QK8_0 * codecs.Q8_0_BLOCK_BYTES
    if fmt.encoding == MLX_AFFINE:
        sb = np.dtype(_SCALE_DTYPE[fmt.scale_dtype]).itemsize
        return n * fmt.bits // 8 + 2 * (n // fmt.group_size) * sb
    raise ValueError(fmt.encoding)


def chunk_frame_bytes(fmt: TensorFormat, h: int, t: int, d: int) -> int:
    return FRAME.size + CHUNK.size + payload_bytes(fmt, h, t, d)


def _chunk_limit(desc: Descriptor) -> int:
    # Even a one-token chunk allocates the entire destination tensor.
    h, n = desc.n_head_kv, desc.n_tokens
    largest = max(
        *(payload_bytes(desc.layer_format(w, i), h, n - desc.first_token(i), d)
          for i in range(len(desc.layer_formats) or 1)
          for w, d in ((K, desc.head_dim), (V, desc.head_dim_v))),
        payload_bytes(desc.index.fmt, 1, n, desc.index.dim) if desc.index is not None else 0,
    )
    if largest > MAX_TENSOR_BYTES:
        raise ValueError("XKV tensor exceeds allocation limit")
    return min(MAX_FRAME_BYTES, CHUNK.size + largest)


def _rows(a: np.ndarray, dtype=None) -> list[np.ndarray]:
    """Keep adjacent heads together; token slices may leave gaps between heads."""
    if a.flags.c_contiguous:
        return [np.ascontiguousarray(a, dtype=dtype)]
    return [np.ascontiguousarray(r, dtype=dtype) for r in a]


def _q8_0_parts(d: np.ndarray, qs: np.ndarray) -> list:
    """Q8_0 chunk bytes. A record-backed tensor rides its packed blocks as views;
    anything else is packed per chunk."""
    span = codecs.q8_0_record_span(d, qs)
    if span is not None:
        rec, a = span
        b = a + d.shape[1]
        if a == 0 and b == rec.shape[1]:
            return [rec.view(np.uint8)]
        return [rec[i, a:b].view(np.uint8) for i in range(rec.shape[0])]
    return [codecs.q8_0_pack(d, qs)]


def _tensor_parts(t: EncodedTensor) -> list:
    """The chunk's tensor bytes as contiguous buffers in wire order."""
    e = t.encoding
    if e in _ELEM_DTYPE:
        x = _rows(t.data["x"], _ELEM_DTYPE[e])
        return [np.ascontiguousarray(t.data["scale"], dtype="<f4"), *x] if e == F8E4M3 else x
    if e == Q8_0:
        return _q8_0_parts(t.data["d"], t.data["qs"])
    if e == MLX_AFFINE:
        return [r for p in ("wq", "scales", "biases") for r in _rows(t.data[p])]
    raise ValueError(e)


def _parts_fn(t: EncodedTensor):
    """(a, b) -> the wire parts of t[:, a:b]. Writer.layer builds one per tensor so a
    chunked layer pays its slicing and record checks once, not once per chunk."""
    e = t.encoding
    if e in _ELEM_DTYPE:
        x, dt = t.data["x"], _ELEM_DTYPE[e]
        if e == F8E4M3:
            scale = np.ascontiguousarray(t.data["scale"], dtype="<f4")
            return lambda a, b: [scale, *_rows(x[:, a:b], dt)]
        return lambda a, b: _rows(x[:, a:b], dt)
    if e == Q8_0:
        d, qs = t.data["d"], t.data["qs"]
        span = codecs.q8_0_record_span(d, qs)
        if span is not None:
            rec, off = span
            h, s = rec.shape[0], rec.shape[1]

            def parts(a, b, rec=rec, off=off, h=h, s=s):
                if off == 0 and a == 0 and b == s:
                    return [rec.view(np.uint8)]
                return [rec[i, off + a : off + b].view(np.uint8) for i in range(h)]

            return parts
        return lambda a, b: [codecs.q8_0_pack(d[:, a:b], qs[:, a:b])]
    if e == MLX_AFFINE:
        wq, sc, bi = (t.data[p] for p in ("wq", "scales", "biases"))
        return lambda a, b: [r for p in (wq, sc, bi) for r in _rows(p[:, a:b])]
    raise ValueError(e)


@dataclass
class _Slot:
    """One (layer, tensor) being received: its final arrays, filled chunk by chunk."""

    tensor: EncodedTensor
    arrays: list[np.ndarray]  # wire order, each [H, n_tokens, ...]
    spans: list[tuple[int, int]] = field(default_factory=list)
    covered: int = 0


def _slot(fmt: TensorFormat, h: int, n: int, d: int, alloc=np.empty) -> _Slot:
    """A slot's final arrays. `alloc(shape, dtype)` lets a pagepool.PagePool supply them."""
    e = fmt.encoding
    out = EncodedTensor(e, (h, n, d), fmt.dim_order, fmt.hadamard)
    if e in _ELEM_DTYPE:
        out.data["x"] = alloc((h, n, d), _ELEM_DTYPE[e])
        return _Slot(out, [out.data["x"]])
    if e == Q8_0:
        rec = alloc((h, n, d // codecs.QK8_0), codecs.Q8_0_BLOCK)
        out.data["d"], out.data["qs"] = rec["d"], rec["qs"]
        return _Slot(out, [rec])
    sdt = np.dtype(_SCALE_DTYPE[fmt.scale_dtype])
    out.data["wq"] = alloc((h, n, d * fmt.bits // 32), "<u4")
    out.data["scales"] = alloc((h, n, d // fmt.group_size), sdt)
    out.data["biases"] = alloc((h, n, d // fmt.group_size), sdt)
    out.params = {"group_size": fmt.group_size, "bits": fmt.bits, "scale_dtype": fmt.scale_dtype}
    return _Slot(out, [out.data[p] for p in ("wq", "scales", "biases")])


def _byte_view(a: np.ndarray) -> memoryview:
    return memoryview(a.reshape(-1).view(np.uint8))


def _check_tiling(spans: list[tuple[int, int]], n_tokens: int, first: int = 0) -> None:
    covered = first
    for a, t in sorted(spans):
        if a != covered:
            raise ValueError(f"XKV chunk gap or overlap at token {covered}")
        covered += t
    if covered != n_tokens:
        raise ValueError(f"XKV chunks cover {covered} of {n_tokens} tokens")


def _planes(desc: Descriptor, layer: int) -> tuple[int, ...]:
    """The tensors a KV layer sends."""
    return (K, V, INDEX) if desc.index is not None and layer in desc.index.layers else (K, V)


def _plane(desc: Descriptor, layer: int, which: int) -> tuple[TensorFormat, int, int]:
    """(format, heads, width) of one tensor of a KV layer."""
    if which == INDEX:
        return desc.index.fmt, 1, desc.index.dim
    return desc.layer_format(which, layer), desc.n_head_kv, desc.head_dim if which == K else desc.head_dim_v


def layer_planes(desc: Descriptor, layer: int) -> list[tuple[TensorFormat, int, int]]:
    """(format, heads, width) of every tensor a KV layer sends."""
    return [_plane(desc, layer, w) for w in _planes(desc, layer)]


def slice_tokens(t: EncodedTensor, a: int, b: int) -> EncodedTensor:
    data = {k: (v if k == "scale" else v[:, a:b]) for k, v in t.data.items()}
    return EncodedTensor(t.encoding, (t.shape[0], b - a, t.shape[2]), t.dim_order, t.hadamard, data, t.params)


def prefix_digest(desc: Descriptor, tokens, ks, vs) -> str:
    """Hash the actual wire representation, not just the prompt or a model alias."""
    end = desc.tail_offset_tokens
    layout = replace(desc, n_tokens=end, prefix_hash="", next_token=-1, extra={})
    h = hashlib.sha256(layout.to_json())
    h.update(np.ascontiguousarray(tokens[:end], dtype="<u4"))
    for pair in zip(ks, vs, strict=True):
        for tensor in pair:
            for part in _tensor_parts(slice_tokens(tensor, 0, end)):
                h.update(part)
    return h.hexdigest()


def format_of(t: EncodedTensor) -> TensorFormat:
    if t.encoding == MLX_AFFINE:
        p = t.params
        return TensorFormat(t.encoding, t.dim_order, t.hadamard, p["group_size"], p["bits"], p["scale_dtype"])
    return TensorFormat(t.encoding, t.dim_order, t.hadamard)


def collect(out: list):
    """A Writer sink that appends each frame to out as bytes."""
    return lambda parts: out.append(b"".join(parts))


def frame(ftype: int, seq: int, parts) -> tuple:
    """One frame's buffers: its header, with the CRC-32 over parts, followed by parts."""
    crc, n = 0, 0
    for p in parts:
        crc, n = zlib.crc32(p, crc), n + memoryview(p).nbytes
    return (FRAME.pack(MAGIC, ftype, 0, 0, seq, crc, n), *parts)


class Writer:
    """Emits each frame to sink(parts), a tuple of contiguous buffers that concatenate to the frame.

    CHUNK frames may arrive in any order.
    """

    def __init__(self, sink, desc: Descriptor):
        self.sink, self.desc, self.seq = sink, desc, 0
        self._frame(DESCRIPTOR, desc.to_json())

    def _frame(self, ftype: int, *parts) -> None:
        self.sink(frame(ftype, self.seq, parts))
        self.seq += 1

    def tokens(self, ids) -> None:
        self._frame(TOKENS, np.ascontiguousarray(ids, dtype="<u4"))

    def state(self, layer: int, kind: str, x: np.ndarray) -> None:
        """One recurrent-state array of a linear-attention layer, float32 in the descriptor's shape."""
        if layer not in self.desc.state_layers or list(x.shape) != self.desc.state_shapes.get(kind):
            raise ValueError(f"state {kind} {list(x.shape)} of layer {layer} is not in the descriptor")
        self._frame(STATE, STATE_HEAD.pack(layer, STATE_KINDS.index(kind)), np.ascontiguousarray(x, "<f4"))

    def chunk(self, layer: int, which: int, token_start: int, t: EncodedTensor) -> None:
        if which not in _planes(self.desc, layer):
            raise ValueError(f"KV layer {layer} has no tensor {which} in the descriptor")
        fmt, _, _ = _plane(self.desc, layer, which)
        if format_of(t) != fmt:
            raise ValueError(f"tensor format {format_of(t)} does not match the descriptor {fmt}")
        head = CHUNK.pack(layer, which, 0, 0, token_start, t.shape[1])
        self._frame(CHUNK_FRAME, head, *_tensor_parts(t))

    def layer(self, layer: int, k: EncodedTensor, v: EncodedTensor, tokens_per_chunk: int,
              index: EncodedTensor | None = None) -> None:
        """One KV layer. A later loop pass passes only the tokens it holds (Descriptor.first_token)."""
        first = self.desc.first_token(layer)
        tensors = (k, v) if index is None else (k, v, index)
        planes = _planes(self.desc, layer)
        if len(tensors) != len(planes) or (
                (self.desc.loop or self.desc.index) and any(t.shape[1] != self.desc.n_tokens - first for t in tensors)):
            raise ValueError(f"KV layer {layer} does not hold the tensors and tokens the descriptor names")
        emit = []
        for which, t in zip(planes, tensors, strict=True):
            fmt, _, _ = _plane(self.desc, layer, which)
            if format_of(t) != fmt:
                raise ValueError(f"tensor format {format_of(t)} does not match the descriptor {fmt}")
            emit.append(_parts_fn(t))
        for a in range(self.desc.wire_start, k.shape[1], tokens_per_chunk):
            b = min(a + tokens_per_chunk, k.shape[1])
            for which, fn in enumerate(emit):
                self._frame(CHUNK_FRAME, CHUNK.pack(layer, which, 0, 0, first + a, b - a), *fn(a, b))

    def end(self) -> None:
        self._frame(END)


@dataclass
class Sequence:
    desc: Descriptor
    tokens: np.ndarray
    k: list[EncodedTensor]
    v: list[EncodedTensor]
    states: dict[int, dict[str, np.ndarray]] = field(default_factory=dict)  # model layer -> kind -> array
    index: dict[int, EncodedTensor] = field(default_factory=dict)  # KV layer -> indexer keys


@dataclass
class _Prefix:
    layout: tuple
    tokens: bytes
    layers: abc.Sequence[tuple[EncodedTensor, EncodedTensor]]  # in memory, or ssd_kv.SpilledLayers
    desc: Descriptor | None = None  # the reply's descriptor; lets a shorter slice re-digest


def _prefix_layout(d: Descriptor) -> tuple:
    return (d.tail_offset_tokens, d.n_layer, tuple(d.kv_layers), d.n_head_kv, d.head_dim,
            d.head_dim_v, d.rope_style, d.rope_theta, d.pos0)


def slice_prefix(snap: _Prefix, end: int) -> _Prefix:
    """A `snap` trimmed to `end` tokens: views into its arrays plus a desc for the new tail.

    Only in-memory layers slice free of charge; callers refuse disk-spilled snapshots."""
    if snap.desc is None:
        raise ValueError("prefix snapshot carries no descriptor to slice by")
    if not 0 < end <= len(snap.tokens) // 4:
        raise ValueError("prefix slice length outside the snapshot")
    desc = replace(snap.desc, tail_offset_tokens=end, n_tokens=end)
    layers = [(slice_tokens(k, 0, end), slice_tokens(v, 0, end)) for k, v in snap.layers]
    return _Prefix(_prefix_layout(desc), snap.tokens[: 4 * end], layers, desc)


def slice_digest(snap: _Prefix, end: int, ids) -> str:
    """The digest a producer computes for `snap`'s first `end` tokens, without a round trip.

    `ids` are the request's token ids; snap.tokens[:end] == ids[:end] must already hold."""
    if snap.desc is None:
        raise ValueError("prefix snapshot carries no descriptor to re-digest")
    ks = [k for k, _ in snap.layers]
    vs = [v for _, v in snap.layers]
    return prefix_digest(replace(snap.desc, tail_offset_tokens=end), ids, ks, vs)


def _copy_prefix(tensor: EncodedTensor, end: int, alloc=np.empty) -> EncodedTensor:
    part = slice_tokens(tensor, 0, end)
    data = {name: alloc(a.shape, a.dtype) for name, a in part.data.items()}
    for name, b in data.items():
        np.copyto(b, part.data[name])
    return replace(part, data=data, params=part.params.copy())


def _restore_prefix(tensor: EncodedTensor, cached: EncodedTensor) -> None:
    if format_of(tensor) != format_of(cached):
        raise ValueError("XKV prefix tensor format changed")
    for name, a in cached.data.items():
        if name == "scale":
            if tensor.data.setdefault(name, a.copy()).tobytes() != a.tobytes():
                raise ValueError("XKV prefix f8e4m3 scale changed")
        else:
            tensor.data[name][:, :cached.shape[1]] = a


class Reader:
    """Incremental parser that writes each chunk straight into its layer's final arrays.

    push() takes a whole frame. A socket receiver can instead read a chunk's
    16-byte header, ask chunk_targets() where its bytes go, read them there,
    and call commit_chunk(). Both return the index of a layer once its K and V
    tile [0, n_tokens), so a receiver can load layer l while later layers are
    still in flight. `pool` (a pagepool.PagePool) supplies the slot and
    prefix-snapshot buffers, recycling them across requests.
    """

    def __init__(self, prefix_cache: dict | None = None, pool=None):
        self.seq, self.done = 0, False
        self.desc: Descriptor | None = None
        self._lengths: dict[int, abc.Collection[int]] = {DESCRIPTOR: range(1, MAX_DESCRIPTOR_BYTES + 1)}
        self._state_sizes: dict[str, int] = {}
        self._prefix_cache = prefix_cache
        self._prefix: _Prefix | None = None
        self._cache_key: tuple[str, str] | None = None
        self.tokens = np.zeros(0, np.uint32)
        self._alloc = pool.acquire if pool is not None else np.empty
        self._slots: dict[tuple[int, int], _Slot] = {}
        self.layers: dict[int, tuple[EncodedTensor, ...]] = {}  # K, V and, for an indexed layer, its indexer keys
        self.states: dict[int, dict[str, np.ndarray]] = {}

    def _check_prefix_tokens(self, desc: Descriptor) -> None:
        if self._prefix is not None and self._prefix.tokens != self.tokens[: desc.tail_offset_tokens].tobytes():
            raise ValueError("XKV prefix token IDs changed")

    def _header(self, header: bytes | memoryview) -> tuple[int, int, int]:
        if self.done:
            raise ValueError("XKV frame after END")
        if len(header) != FRAME.size or self.seq >= MAX_FRAMES:
            raise ValueError(f"corrupt XKV frame {self.seq}")
        magic, ftype, flags, reserved, fseq, crc, n = FRAME.unpack(header)
        if magic != MAGIC or flags or reserved or fseq != self.seq:
            raise ValueError(f"corrupt XKV frame {self.seq}")
        self._check_length(ftype, n)
        return ftype, crc, n

    def _check_length(self, ftype: int, n: int) -> None:
        if ftype == TOKENS and self.seq != 1:
            raise ValueError("unexpected XKV TOKENS frame")
        if n not in self._lengths.get(ftype, ()):
            if ftype == DESCRIPTOR and self.desc is not None:
                raise ValueError("second XKV DESCRIPTOR")
            if ftype == TOKENS:
                raise ValueError("invalid XKV TOKENS length")
            raise ValueError(f"corrupt XKV frame {self.seq}")

    def payload_len(self, header: bytes | memoryview) -> int:
        """Payload length named by the next frame's header, checked before the payload is read."""
        return self._header(header)[2]

    def push(self, header: bytes | memoryview, payload: bytes | memoryview) -> int | None:
        ftype, crc, n = self._header(header)
        if len(payload) != n or zlib.crc32(payload) != crc:
            raise ValueError(f"corrupt XKV frame {self.seq}")
        if ftype == CHUNK_FRAME:
            head = payload[: CHUNK.size]
            targets = self._chunk_targets(n, head)
            o = CHUNK.size
            for tg in targets:
                tg[:] = payload[o : o + tg.nbytes]
                o += tg.nbytes
            return self.record_chunk(head, targets)
        if ftype == DESCRIPTOR:
            desc = Descriptor.from_json(bytes(payload))
            self._begin(desc)
            self.desc = desc
        elif ftype == TOKENS:
            self.tokens = np.frombuffer(payload, "<u4").copy()
            self._check_prefix_tokens(self.require_desc())
        elif ftype == STATE:
            desc = self.require_desc()
            self._check_prefix_tokens(desc)
            self._state(desc, payload)
        self._advance()
        self.done = ftype == END
        return None

    def _begin(self, desc: Descriptor) -> None:
        self._state_sizes = {k: STATE_HEAD.size + 4 * math.prod(s) for k, s in desc.state_shapes.items()}
        if any(size > MAX_FRAME_BYTES for size in self._state_sizes.values()):
            raise ValueError("XKV STATE exceeds frame limit")
        self._lengths = {
            TOKENS: (0, 4 * desc.n_tokens),  # Legacy v1 writers send an empty frame for absent IDs.
            CHUNK_FRAME: range(CHUNK.size, _chunk_limit(desc) + 1),
            STATE: self._state_sizes.values(),
            END: (0,),
        }
        if self._prefix_cache is not None and desc.prefix_hash and desc.tail_offset_tokens:
            self._cache_key = (desc.model_id, desc.prefix_hash)
            self._prefix = self._prefix_cache.get(self._cache_key)
            if self._prefix is not None:
                if self._prefix.layout != _prefix_layout(desc):
                    raise ValueError("XKV prefix layout changed")
                # A prefix on disk (ssd_kv) streams in while the tail crosses the network.
                prefetch = getattr(self._prefix.layers, "prefetch", None)
                if prefetch is not None:
                    prefetch()

    def _state(self, desc: Descriptor, payload: bytes | memoryview) -> None:
        layer, k = STATE_HEAD.unpack(payload[: STATE_HEAD.size])
        kind = STATE_KINDS[k] if k < len(STATE_KINDS) else None
        held = self.states.setdefault(layer, {})
        if layer not in desc.state_layers or kind is None or kind not in self._state_sizes or kind in held:
            raise ValueError(f"XKV STATE frame for layer {layer} kind {k} is not in the descriptor or repeats")
        if len(payload) != self._state_sizes[kind]:
            raise ValueError(f"corrupt XKV frame {self.seq}")
        held[kind] = np.frombuffer(payload[STATE_HEAD.size :], "<f4").reshape(desc.state_shapes[kind]).copy()

    def _advance(self) -> None:
        if self.done:
            raise ValueError("XKV frame after END")
        self.seq += 1

    def require_desc(self) -> Descriptor:
        if self.desc is None:
            raise ValueError("XKV stream must start with a DESCRIPTOR")
        return self.desc

    def _slot_for(self, desc: Descriptor, layer: int, which: int) -> _Slot:
        if (layer, which) not in self._slots:
            fmt, h, d = _plane(desc, layer, which)
            self._slots[layer, which] = _slot(fmt, h, desc.n_tokens - desc.first_token(layer), d, self._alloc)
        return self._slots[layer, which]

    def chunk_targets(self, header: bytes | memoryview, chunk_head: bytes | memoryview) -> list[memoryview]:
        """Writable byte views, in wire order, where the chunk's tensor bytes belong."""
        ftype, _, n = self._header(header)
        if ftype != CHUNK_FRAME or len(chunk_head) != CHUNK.size:
            raise ValueError(f"corrupt XKV frame {self.seq}")
        return self._chunk_targets(n, chunk_head)

    def _chunk_targets(self, n: int, chunk_head: bytes | memoryview) -> list[memoryview]:
        desc = self.require_desc()
        layer, which, res0, res1, a, t = CHUNK.unpack(chunk_head)
        if (res0, res1) != (0, 0):
            raise ValueError(f"corrupt XKV frame {self.seq}")
        self._check_prefix_tokens(desc)
        first = desc.first_token(layer)
        if layer >= desc.n_layer or which not in _planes(desc, layer) or not first <= a < a + t <= desc.n_tokens:
            raise ValueError(f"XKV chunk names layer {layer} tensor {which} tokens {a}+{t} outside the descriptor")
        if layer in self.layers:
            raise ValueError(f"XKV chunk for completed layer {layer}")
        fmt, h, d = _plane(desc, layer, which)
        if n != CHUNK.size + payload_bytes(fmt, h, t, d):
            raise ValueError(f"corrupt XKV frame {self.seq}")
        slot = self._slot_for(desc, layer, which)
        scale = [_byte_view(self._alloc((h,), "<f4"))] if fmt.encoding == F8E4M3 else []
        a -= first
        return scale + [_byte_view(arr[i, a : a + t]) for arr in slot.arrays for i in range(h)]

    def commit_chunk(self, header: bytes | memoryview, chunk_head: bytes | memoryview, targets) -> int | None:
        """Verify the CRC over the chunk's bytes, now in targets, and record the chunk."""
        if not chunk_crc_ok(header, chunk_head, targets):
            raise ValueError(f"corrupt XKV frame {self.seq}")
        return self.record_chunk(chunk_head, targets)

    def record_chunk(self, chunk_head: bytes | memoryview, targets) -> int | None:
        """Record a chunk whose bytes are in targets; the caller owns its CRC check (chunk_crc_ok)."""
        self._advance()
        desc = self.require_desc()
        layer, which, _, _, a, t = CHUNK.unpack(chunk_head)
        slot = self._slots[layer, which]
        if slot.tensor.encoding == F8E4M3:
            scale = np.frombuffer(targets[0], "<f4").copy()
            if slot.tensor.data.setdefault("scale", scale).tobytes() != scale.tobytes():
                raise ValueError("f8e4m3 chunks of one tensor carry different scales")
        slot.spans.append((a, t))
        slot.covered += t
        # A two-segment stream with a prefix-hit only tiles [tail_offset, n_tokens);
        # a cache miss tiles [0, n_tokens) as always (the prefix is transferred).
        need = desc.n_tokens - (desc.tail_offset_tokens if self._prefix else desc.first_token(layer))
        if all(self._slots.get((layer, w)) and self._slots[layer, w].covered >= need for w in _planes(desc, layer)):
            return self._complete(layer)
        return None

    def _complete(self, layer: int) -> int:
        desc = self.require_desc()
        self._check_prefix_tokens(desc)
        slots = {w: self._slots.pop((layer, w)) for w in _planes(desc, layer)}
        cached = self._prefix.layers[layer] if self._prefix is not None else None
        for which, s in slots.items():
            if self._prefix is not None:
                tail = desc.tail_offset_tokens
                if s.spans and min(s.spans)[0] != tail:
                    raise ValueError(f"XKV prefix-hit stream must start chunks at token {tail}")
                s.spans.append((0, tail))
            _check_tiling(s.spans, desc.n_tokens, desc.first_token(layer))
            if cached is not None:
                _restore_prefix(s.tensor, cached[which])
        self.layers[layer] = tuple(s.tensor for s in slots.values())
        return layer

    def finish(self) -> Sequence:
        desc = self.desc
        if desc is None or not self.done:
            raise ValueError("truncated XKV stream")
        if len(self.tokens) not in (0, desc.n_tokens):
            raise ValueError(f"TOKENS frame holds {len(self.tokens)} ids for {desc.n_tokens} tokens")
        self._check_prefix_tokens(desc)
        if len(self.layers) != desc.n_layer:
            self._finish_empty_tail(desc)
        if any(set(self.states.get(layer, {})) != set(desc.state_shapes) for layer in desc.state_layers):
            raise ValueError("XKV stream ended without every recurrent state of the descriptor")
        pairs = [self.layers[i][:2] for i in range(desc.n_layer)]
        index = {i: self.layers[i][INDEX] for i in (desc.index.layers if desc.index is not None else ())}
        if self._cache_key is not None:
            self._finish_prefix(desc, pairs)
        return Sequence(desc, self.tokens, [k for k, _ in pairs], [v for _, v in pairs], self.states, index)

    def _finish_empty_tail(self, desc: Descriptor) -> None:
        # Only empty sequences and fully cached prefixes can complete without any chunks.
        if desc.n_tokens and not (self._prefix and desc.tail_offset_tokens == desc.n_tokens):
            raise ValueError("XKV chunk gap or overlap: incomplete layer coverage")
        for layer in range(desc.n_layer):
            if layer not in self.layers:
                for w in _planes(desc, layer):
                    self._slot_for(desc, layer, w)
                self._complete(layer)

    def _finish_prefix(self, desc: Descriptor, pairs: list[tuple[EncodedTensor, EncodedTensor]]) -> None:
        # Publish one owned snapshot only after END, tiling and recurrent-state validation.
        tail = desc.tail_offset_tokens
        ids = self.tokens[:tail].tobytes()
        if self._prefix is None:
            layers = [(_copy_prefix(k, tail, self._alloc), _copy_prefix(v, tail, self._alloc)) for k, v in pairs]
            self._prefix_cache[self._cache_key] = _Prefix(_prefix_layout(desc), ids, layers, desc)
        elif self._prefix.tokens != ids:
            raise ValueError("XKV prefix token IDs changed")


def chunk_crc_ok(header: bytes | memoryview, chunk_head: bytes | memoryview, targets) -> bool:
    """Whether a CHUNK frame's CRC matches its 16-byte head followed by the tensor bytes in targets."""
    expected_crc, n = FRAME.unpack(header)[-2:]
    crc = zlib.crc32(chunk_head)
    size = len(chunk_head)
    for tg in targets:
        crc = zlib.crc32(tg, crc)
        size += len(tg)
    return size == n and crc == expected_crc


def read(buf: bytes, prefix_cache: dict | None = None, pool=None) -> Sequence:
    """Parse one complete stream; verifies magic, order, CRCs, full token coverage, and nothing after END.

    `prefix_cache` enables the two-segment handoff: when it holds the
    declared (model_id, prefix_hash), chunks may start at tail_offset_tokens and
    the cached prefix splices in; a fresh full-coverage stream seeds the cache.
    `pool` (a pagepool.PagePool) recycles the buffers the layers land in.
    """
    mv, o, r = memoryview(buf), 0, Reader(prefix_cache, pool)
    while o + FRAME.size <= len(mv) and not r.done:
        header = mv[o : o + FRAME.size]
        n = r.payload_len(header)
        r.push(header, mv[o + FRAME.size : o + FRAME.size + n])
        o += FRAME.size + n
    if r.done and o != len(mv):
        raise ValueError(f"{len(mv) - o} XKV bytes after END")
    return r.finish()
