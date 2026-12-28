"""llama.cpp sequence state (llama_state_seq_get_data / _set_data) <-> EncodedTensor.

Layout at llama.cpp aa16847d7c49 (2026-12-07), all little-endian:

  u32 io_magic 0xaf143cd8, i32 seq_id            (llama-context.cpp state_seq_get_data)
  u32 n_stream; per stream: u32 cell_count        (llama-kv-cache.cpp state_write)
    cell_count x { i32 pos, u32 n_seq_id, [ext], n_seq_id x i32 seq_id }   (state_write_meta)
      ext = llama_kv_cell_ext { i32 x, i32 y, i32 tok }, only for M-RoPE / PLE models
    u32 v_trans, u32 n_layer, u32 n_rot_k, u32 n_rot_v [, 32B state_policy_fp]  (state_write_data)
    n_layer x { i32 k_type, u64 k_row_bytes, cell_count rows }
    v_trans == 0: n_layer x { i32 v_type, u64 v_row_bytes, cell_count rows }
    v_trans == 1: n_layer x { i32 v_type, u32 v_elem_bytes, u32 n_embd_v_gqa,
                              n_embd_v_gqa x cell_count elements }
A row is one token's n_embd_gqa = H_kv * D values, head-major (ggml ne0 = D).

SandRunes extensions (opt-in via parse() flags so stock llama.cpp stays strict):
  - `has_policy_fp=True`: 32-byte `llama_kv_cache::state_policy_fp` after n_rot_v.
  - `DeltaNet.ple_layers`: inline Qwen4 PLE conv1d row `{ u64 p_size_row, p_l bytes }`
    immediately following each listed layer's `r_l[il]` row in `llama_memory_recurrent`.
  - `allow_trailing_indexer=True`: preserves the Qwen4 `llama_memory_hybrid_idx`
    `mem_idx` cache suffix verbatim on `GgmlSeqState.trailing_indexer`.
  - Note: SandRunes `rs_replay` (in-process rollback replay) alters `r_l` row widths
    and appends `spk/spv/spgb` tensors; it is an engine-internal layout, not cross-engine XKV.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

from .. import codecs, rope
from ..tensor import BF16, F16, F32, Q8_0, EncodedTensor

IO_MAGIC = 0xAF143CD8
POLICY_FP_BYTES = 32
GGML_TYPES = {0: F32, 1: F16, 8: Q8_0, 30: BF16}
GGML_TYPE_IDS = {v: k for k, v in GGML_TYPES.items()}
_ELEM = {F32: np.dtype("<f4"), F16: np.dtype("<f2"), BF16: np.dtype("<u2")}


@dataclass(frozen=True)
class DeltaNet:
    """The linear-attention layers of a gated delta-net hybrid (qwen3_5 / qwen4) and their state shapes."""

    layers: tuple[int, ...]  # model layer indices
    hk: int
    hv: int
    dk: int
    dv: int
    kernel: int  # conv kernel width
    ple_layers: tuple[int, ...] = ()  # SandRunes Qwen4 layers carrying inline p_l (PLE conv1d) rows

    @property
    def shapes(self) -> dict[str, list[int]]:
        """MLX's layout: conv [kernel - 1, channels], delta [Hv, Dv, Dk]; channels are Q, K, V in HF order."""
        return {
            "conv": [self.kernel - 1, 2 * self.hk * self.dk + self.hv * self.dv],
            "delta": [self.hv, self.dv, self.dk],
        }


@dataclass
class GgmlSeqState:
    seq_id: int
    positions: np.ndarray  # int32 [S]
    v_trans: bool
    n_rot_k: int
    n_rot_v: int
    k: list[EncodedTensor]
    v: list[EncodedTensor]
    cell_ext: np.ndarray | None = None  # int32 [S, 3]: x, y, tok
    states: list[tuple[int, str, np.ndarray]] = field(default_factory=list)  # (layer, kind, float32 array)
    policy_fp: bytes | None = None  # 32-byte SandRunes state_policy_fp when present
    ple_states: list[tuple[int, bytes]] = field(default_factory=list)  # (layer, raw p_l bytes) for Qwen4 PLE conv1d
    trailing_indexer: bytes | None = None  # raw llama_memory_hybrid_idx mem_idx suffix when preserved


class _Reader:
    def __init__(self, buf: bytes):
        self.b, self.o = memoryview(buf), 0

    def take(self, fmt: str) -> tuple[int, ...]:
        vals = struct.unpack_from("<" + fmt, self.b, self.o)
        self.o += struct.calcsize("<" + fmt)
        return vals

    def one(self, fmt: str) -> int:
        return self.take(fmt)[0]

    def raw(self, n: int) -> memoryview:
        out = self.b[self.o : self.o + n]
        if len(out) != n:
            raise ValueError("truncated llama.cpp state")
        self.o += n
        return out


def _read_cells(r: _Reader, count: int, has_ext: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """Read the fixed-stride prefix, stopping at the first variable-width cell."""
    pos = np.empty(count, dtype=np.int32)
    ext = np.empty((count, 3), dtype=np.int32) if has_ext else None
    words = 6 if has_ext else 3
    fixed = min(count, (len(r.b) - r.o) // (words * 4))
    if fixed:
        cells = np.frombuffer(r.b, dtype="<i4", count=fixed * words, offset=r.o).reshape(fixed, words)
        variable = cells[:, 1] != 1
        first = int(variable.argmax())
        if variable[first]:
            fixed = first
        pos[:fixed] = cells[:fixed, 0]
        if ext is not None:
            ext[:fixed] = cells[:fixed, 2:5]
        r.o += fixed * words * 4

    for i in range(fixed, count):
        pos[i], n_seq = r.take("iI")
        if ext is not None:
            ext[i] = r.take("iii")
        r.raw(4 * n_seq)
    return pos, ext


def _rows_to_tensor(raw, ty: str, s: int, h: int, d: int, dim_order: str, rot: int) -> EncodedTensor:
    if ty == Q8_0:
        dd, qs = codecs.q8_0_unpack(raw, (s, h), d)
        # Keep the packed mmap alive through the field views. The wire writer
        # already packs head-major chunks, so parse need not split whole layers.
        data = {"d": dd.swapaxes(0, 1), "qs": qs.swapaxes(0, 1)}
    else:
        x = np.frombuffer(raw, dtype=_ELEM[ty], count=s * h * d).reshape(s, h, d)
        # A view of the state, not a copy: wire.Writer copies one chunk at a time, and emit() of an
        # unchanged view is the original bytes. A 64K-token state is GBs; a full copy costs a page fault
        # per 4 KiB of fresh memory (about 240 MB/s measured), several times the wire time.
        data = {"x": x.transpose(1, 0, 2)}
    return EncodedTensor(ty, (h, s, d), dim_order, rot, data)


def parse(
    buf: bytes,
    n_head_kv: int,
    head_dim: int,
    head_dim_v: int | None = None,
    k_dim_order: str = rope.HF,
    has_cell_ext: bool = False,
    delta: DeltaNet | None = None,
    has_policy_fp: bool = False,
    allow_trailing_indexer: bool = False,
) -> GgmlSeqState:
    """Parse one sequence's state. k_dim_order: rope.GGML_LLAMA_PERMUTED for
    architectures whose converter permutes Q/K (LLaMA family), else rope.HF.
    delta: a hybrid's linear-attention layers, whose recurrent state follows the KV.
    has_policy_fp: read SandRunes' 32-byte llama_kv_cache::state_policy_fp.
    allow_trailing_indexer: preserve a valid trailing llama_memory_hybrid_idx mem_idx section."""
    head_dim_v = head_dim_v or head_dim
    r = _Reader(buf)
    magic, seq_id = r.take("Ii")
    if magic != IO_MAGIC:
        raise ValueError(f"bad llama.cpp state magic {magic:#x}")
    n_stream = r.one("I")
    if n_stream != 1:
        raise NotImplementedError("multi-stream (non-unified) KV state")
    s = r.one("I")
    pos, ext = _read_cells(r, s, has_cell_ext)
    v_trans, n_layer, n_rot_k, n_rot_v = r.take("IIII")
    policy_fp = bytes(r.raw(POLICY_FP_BYTES)) if has_policy_fp else None
    h, d, dv = n_head_kv, head_dim, head_dim_v
    ks, vs = [], []
    for _ in range(n_layer):
        ty, row = r.take("iQ")
        ty = GGML_TYPES[ty]
        ks.append(_rows_to_tensor(r.raw(row * s), ty, s, h, d, k_dim_order, n_rot_k))
    for _ in range(n_layer):
        if not v_trans:
            ty, row = r.take("iQ")
            ty = GGML_TYPES[ty]
            vs.append(_rows_to_tensor(r.raw(row * s), ty, s, h, dv, rope.HF, n_rot_v))
        else:
            ty, el, n_embd = r.take("iII")
            ty = GGML_TYPES[ty]
            x = np.frombuffer(r.raw(el * n_embd * s), dtype=_ELEM[ty]).reshape(h, dv, s)
            vs.append(EncodedTensor(ty, (h, s, dv), rope.HF, n_rot_v, {"x": x.transpose(0, 2, 1)}))  # view, see above
    states, ple_states = _delta_states(r, delta) if delta else ([], [])
    trailing_indexer: bytes | None = None
    if r.o != len(r.b):
        if allow_trailing_indexer and len(r.b) - r.o >= 8:
            idx_streams, idx_cells = struct.unpack_from("<II", r.b, r.o)
            if idx_streams == 1 and idx_cells == s:
                trailing_indexer = bytes(r.b[r.o :])
                r.o = len(r.b)
        if r.o != len(r.b):
            raise ValueError(f"{len(r.b) - r.o} trailing bytes in llama.cpp state")
    return GgmlSeqState(
        seq_id,
        pos,
        bool(v_trans),
        n_rot_k,
        n_rot_v,
        ks,
        vs,
        ext,
        states,
        policy_fp=policy_fp,
        ple_states=ple_states,
        trailing_indexer=trailing_indexer,
    )


def _delta_states(r: _Reader, dn: DeltaNet) -> tuple[list[tuple[int, str, np.ndarray]], list[tuple[int, bytes]]]:
    """llama-memory-recurrent.cpp state_write: u32 cell_count, cells x { i32 pos, u32 n_seq_id, seq ids },
    u32 s_trans, u32 n_layer, then per linear layer { i32 type, u64 row_bytes, conv row [, u64 ple_bytes, ple row] },
    then the same for the delta-rule state. A conv row is ggml [kernel - 1, channels] (time fastest); a state row is
    [Hv, Dv, Dk] (Dk fastest). The converter stores V heads tiled ([r, Hk]); HF and MLX group them ([Hk, r])."""
    if r.one("I") != 1:
        raise NotImplementedError("a recurrent state of more than one cell")
    _, n_seq = r.take("iI")
    r.raw(4 * n_seq)
    s_trans, _ = r.take("II")
    if s_trans:
        raise NotImplementedError("transposed recurrent state")
    kv = 2 * dn.hk * dn.dk
    ple_set = frozenset(dn.ple_layers)
    out = []
    ple_out: list[tuple[int, bytes]] = []
    for kind in ("conv", "delta"):
        shape = dn.shapes[kind]
        for layer in dn.layers:
            ty, row = r.take("iQ")
            if GGML_TYPES.get(ty) != F32 or row != 4 * int(np.prod(shape)):
                raise ValueError(f"layer {layer} {kind} state: type {ty}, {row} bytes; expected f32 {shape}")
            x = np.frombuffer(r.raw(row), "<f4")
            if kind == "conv":
                x = x.reshape(shape[1], shape[0]).T.copy()
                x[:, kv:] = _group_v(x[:, kv:].reshape(shape[0], dn.hv, dn.dv), 1, dn).reshape(shape[0], -1)
                if layer in ple_set:
                    p_row = r.one("Q")
                    ple_out.append((layer, bytes(r.raw(p_row))))
            else:
                x = _group_v(x.reshape(shape), 0, dn)
            out.append((layer, kind, x))
    return out, ple_out


def _group_v(x: np.ndarray, axis: int, dn: DeltaNet) -> np.ndarray:
    """V heads along axis from the converter's tiled order [r, Hk] to HF's grouped order [Hk, r]."""
    s = x.shape
    x = x.reshape(*s[:axis], dn.hv // dn.hk, dn.hk, *s[axis + 1 :])
    return np.ascontiguousarray(np.swapaxes(x, axis, axis + 1)).reshape(s)


def _flat(a: np.ndarray, el: np.dtype) -> memoryview:
    """a's bytes in dtype el with at most one copy: the layout transpose itself.

    ascontiguousarray is free on a view that is already contiguous (a parsed state going back out), and
    astype(copy=False) is free on a matching dtype. The old astype().tobytes() added two full copies.
    """
    return memoryview(np.ascontiguousarray(a).astype(el, copy=False)).cast("B")


def _q8_0_rows(t: EncodedTensor) -> memoryview:
    d, qs = t.data["d"], t.data["qs"]
    records = codecs.q8_0_records(d, qs)
    if records is not None:
        # The wire receiver already interleaved scales and codes in head order.
        # Transpose opaque 34-byte blocks as units, preserving every scale bit.
        blocks = records.view(f"V{codecs.Q8_0_BLOCK_BYTES}")
        rows = np.ascontiguousarray(blocks.swapaxes(0, 1))
    else:
        # Requantized or sliced tensors may not have one packed backing array.
        # Write the strided fields directly; flattening them would copy first.
        scales = d.swapaxes(0, 1)
        rows = np.empty(scales.shape, dtype=codecs.Q8_0_BLOCK)
        rows["d"] = scales
        rows["qs"] = qs.swapaxes(0, 1)
    return memoryview(rows.view(np.uint8).reshape(-1))


def _emit_tensor(t: EncodedTensor):
    h, _, d = t.shape
    row_bytes = h * d * 34 // 32 if t.encoding == Q8_0 else h * d * _ELEM[t.encoding].itemsize
    yield struct.pack("<iQ", GGML_TYPE_IDS[t.encoding], row_bytes)
    if t.encoding == Q8_0:
        yield _q8_0_rows(t)
        return
    rows = t.data["x"].transpose(1, 0, 2)
    el = _ELEM[t.encoding]
    if rows.flags.c_contiguous:
        yield _flat(rows, el)
        return
    # Stream the transpose to the state file while each tile is still hot.
    step = max(1, (512 << 10) // row_bytes)
    for start in range(0, len(rows), step):
        yield _flat(rows[start:start + step], el)


def _cell_array(a, shape):
    return isinstance(a, np.ndarray) and a.dtype == np.int32 and a.shape == shape


def _emit_cells(st: GgmlSeqState):
    pos, ext = st.positions, st.cell_ext
    n = len(pos)
    if not _cell_array(pos, (n,)) or (ext is not None and not _cell_array(ext, (n, 3))):
        # Preserve struct.pack's range checks for non-int32 inputs.
        for i, p in enumerate(pos):
            extra = b"" if ext is None else struct.pack("<iii", *map(int, ext[i]))
            yield struct.pack("<iI", int(p), 1) + extra + struct.pack("<i", st.seq_id)
        return

    batch = 4096
    for start in range(0, n, batch):
        stop = min(start + batch, n)
        cells = np.empty((stop - start, 3 if ext is None else 6), dtype="<i4")
        cells[:, 0] = pos[start:stop]
        cells[:, 1] = 1
        if ext is not None:
            cells[:, 2:5] = ext[start:stop]
        cells[:, -1] = st.seq_id
        yield memoryview(cells).cast("B")


def emit(st: GgmlSeqState) -> bytes:
    return b"".join(emit_parts(st))


def emit_parts(st: GgmlSeqState):
    """Serialize a state that llama_state_seq_set_data accepts. Every tensor must
    already be in the target context's type, dim order, and rotation."""
    s = len(st.positions)
    yield struct.pack("<IiII", IO_MAGIC, st.seq_id, 1, s)
    yield from _emit_cells(st)
    yield struct.pack("<IIII", int(st.v_trans), len(st.k), st.n_rot_k, st.n_rot_v)
    if st.policy_fp is not None:
        if len(st.policy_fp) != POLICY_FP_BYTES:
            raise ValueError(f"policy_fp must be {POLICY_FP_BYTES} bytes, got {len(st.policy_fp)}")
        yield st.policy_fp
    for t in st.k:
        yield from _emit_tensor(t)
    for t in st.v:
        if not st.v_trans:
            yield from _emit_tensor(t)
        else:
            h, _, d = t.shape
            el = _ELEM[t.encoding]
            yield struct.pack("<iII", GGML_TYPE_IDS[t.encoding], el.itemsize, h * d)
            yield _flat(t.data["x"].transpose(0, 2, 1), el)
