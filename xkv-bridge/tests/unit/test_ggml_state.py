import struct

import numpy as np
import pytest

from xkv import rope
from xkv.engines import ggml_state
from xkv.tensor import F16, Q8_0, encode

H, S, D, L = 3, 7, 64, 2


def _state(enc, v_trans, n_rot):
    rng = np.random.default_rng(8)
    ks = [encode(rng.standard_normal((H, S, D)), enc, rope.GGML_LLAMA_PERMUTED, n_rot) for _ in range(L)]
    vs = [encode(rng.standard_normal((H, S, D)), enc, rope.HF, n_rot) for _ in range(L)]
    return ggml_state.GgmlSeqState(0, np.arange(10, 10 + S, dtype=np.int32), v_trans, n_rot, n_rot, ks, vs)


@pytest.mark.parametrize(("enc", "v_trans", "n_rot"), [(F16, False, 0), (F16, True, 0), (Q8_0, False, 64)])
def test_emit_parse_emit_is_byte_identical(enc, v_trans, n_rot):
    st = _state(enc, v_trans, n_rot)
    blob = ggml_state.emit(st)
    back = ggml_state.parse(blob, H, D, k_dim_order=rope.GGML_LLAMA_PERMUTED)
    assert ggml_state.emit(back) == blob
    assert back.positions.tolist() == st.positions.tolist() and back.n_rot_k == n_rot
    for a, b in zip(st.k + st.v, back.k + back.v, strict=True):
        assert np.array_equal(a.decode(), b.decode())


def test_state_size_matches_llama_cpp_layout():
    blob = ggml_state.emit(_state(F16, False, 0))
    meta = 8 + 8 + S * 12 + 16
    tensors = 2 * L * (12 + S * H * D * 2)
    assert len(blob) == meta + tensors


def test_cell_ext_records_are_12_bytes_and_roundtrip():
    st = _state(F16, False, 0)
    st.cell_ext = np.arange(3 * S, dtype=np.int32).reshape(S, 3)
    blob = ggml_state.emit(st)
    assert len(blob) == len(ggml_state.emit(_state(F16, False, 0))) + 12 * S
    back = ggml_state.parse(blob, H, D, k_dim_order=rope.GGML_LLAMA_PERMUTED, has_cell_ext=True)
    assert np.array_equal(back.cell_ext, st.cell_ext) and ggml_state.emit(back) == blob


@pytest.mark.parametrize("has_ext", [False, True])
def test_emit_batches_cells_without_changing_their_bytes(has_ext):
    positions = np.arange(-8192, 8194, dtype=np.int32)[::2]
    ext = np.arange(3 * len(positions), dtype=np.int32).reshape(-1, 3)[::-1] if has_ext else None
    st = ggml_state.GgmlSeqState(17, positions, False, 0, 0, [], [], ext)
    parts = list(ggml_state.emit_parts(st))
    expected = b"".join(
        struct.pack("<iIiiii", p, 1, *ext[i], 17) if has_ext else struct.pack("<iIi", p, 1, 17)
        for i, p in enumerate(positions)
    )
    assert b"".join(parts[1:-1]) == expected
    assert len(parts) < 16  # a streaming writer should not see one write per token


def test_emit_preserves_wider_integer_cells():
    st = _state(F16, False, 0)
    st.cell_ext = np.arange(3 * S, dtype=np.int32).reshape(S, 3)
    expected = ggml_state.emit(st)
    st.positions = st.positions.astype(np.int64)
    st.cell_ext = st.cell_ext.astype(np.int64)
    assert ggml_state.emit(st) == expected


@pytest.mark.parametrize("field", ["positions", "cell_ext"])
def test_emit_rejects_out_of_range_cell_words(field):
    st = _state(F16, False, 0)
    setattr(st, field, np.full(S if field == "positions" else (S, 3), 2**31, dtype=np.int64))
    with pytest.raises(struct.error):
        ggml_state.emit(st)


@pytest.mark.parametrize("has_ext", [False, True])
@pytest.mark.parametrize("seq_counts", [(), (1, 1, 1, 1), (2, 1, 1, 1), (1, 2, 0, 3), (1, 1, 1, 2)])
def test_cell_layout_preserves_positions_and_tensor_boundary(has_ext, seq_counts):
    positions = [-19, 5, 123456, 7][:len(seq_counts)]
    ext = np.arange(-3, -3 + 3 * len(positions), dtype=np.int32).reshape(-1, 3)
    header = struct.pack("<IiII", ggml_state.IO_MAGIC, 17, 1, len(positions))
    cells = []
    for i, (pos, count) in enumerate(zip(positions, seq_counts, strict=True)):
        cells.append(struct.pack("<iI", pos, count))
        if has_ext:
            cells.append(struct.pack("<iii", *ext[i]))
        cells.append(struct.pack(f"<{count}i", *range(count)))
    values = np.arange(len(positions) * D, dtype="<f2").reshape(len(positions), D)
    tensor = struct.pack("<iQ", ggml_state.GGML_TYPE_IDS[F16], D * 2) + values.tobytes()
    blob = b"".join([header, *cells, struct.pack("<IIII", 0, 1, 0, 0), tensor, tensor])

    got = ggml_state.parse(blob, 1, D, has_cell_ext=has_ext)
    assert got.seq_id == 17 and got.positions.tolist() == positions
    assert got.positions.flags.writeable and got.positions.flags.c_contiguous
    if has_ext:
        assert np.array_equal(got.cell_ext, ext)
        assert got.cell_ext.flags.writeable and got.cell_ext.flags.c_contiguous
    else:
        assert got.cell_ext is None
    assert np.array_equal(got.k[0].data["x"][0], values)
    assert np.array_equal(got.v[0].data["x"][0], values)
    with pytest.raises((ValueError, struct.error)):
        ggml_state.parse(blob[:len(header) + sum(map(len, cells)) - 1], 1, D, has_cell_ext=has_ext)


def test_truncated_or_foreign_state_is_rejected():
    blob = ggml_state.emit(_state(F16, False, 0))
    with pytest.raises(ValueError):
        ggml_state.parse(blob[:-1], H, D)
    with pytest.raises(ValueError):
        ggml_state.parse(b"\0" + blob[1:], H, D)


DN = ggml_state.DeltaNet((0, 2), hk=2, hv=6, dk=8, dv=4, kernel=4)  # r = 3 V heads per K head


def _llama_recurrent(conv: dict, delta: dict) -> bytes:
    """llama.cpp's recurrent section for one cell, built index by index: conv rows ggml [K-1, C] (time
    fastest), delta rows [Hv, Dv, Dk], and V heads in the converter's tiled order (HF head g*r+j at j*Hk+g)."""
    r, kv = DN.hv // DN.hk, 2 * DN.hk * DN.dk
    out = [struct.pack("<IiIi", 1, S, 1, 0), struct.pack("<II", 0, 4)]
    for kind, src in (("conv", conv), ("delta", delta)):
        for layer in DN.layers:
            x = src[layer]
            if kind == "conv":
                ll = np.empty((x.shape[1], x.shape[0]), np.float32)
                ll[:kv] = x[:, :kv].T
                for g in range(DN.hk):
                    for j in range(r):
                        hf, tiled = kv + (g * r + j) * DN.dv, kv + (j * DN.hk + g) * DN.dv
                        ll[tiled : tiled + DN.dv] = x[:, hf : hf + DN.dv].T
            else:
                ll = np.empty_like(x)
                for g in range(DN.hk):
                    for j in range(r):
                        ll[j * DN.hk + g] = x[g * r + j]
            out += [struct.pack("<iQ", 0, ll.nbytes), ll.astype("<f4").tobytes()]
    return b"".join(out)


def test_hybrid_state_parses_into_mlx_layout_with_v_heads_regrouped():
    rng = np.random.default_rng(3)
    conv = {layer: rng.standard_normal(DN.shapes["conv"]).astype(np.float32) for layer in DN.layers}
    delta = {layer: rng.standard_normal(DN.shapes["delta"]).astype(np.float32) for layer in DN.layers}
    blob = ggml_state.emit(_state(F16, False, 0)) + _llama_recurrent(conv, delta)
    st = ggml_state.parse(blob, H, D, k_dim_order=rope.GGML_LLAMA_PERMUTED, delta=DN)
    got = {(layer, kind): x for layer, kind, x in st.states}
    assert sorted(got) == [(0, "conv"), (0, "delta"), (2, "conv"), (2, "delta")]
    for layer in DN.layers:
        assert np.array_equal(got[layer, "conv"], conv[layer]) and np.array_equal(got[layer, "delta"], delta[layer])
    with pytest.raises(ValueError, match="trailing"):
        ggml_state.parse(blob + b"\0", H, D, k_dim_order=rope.GGML_LLAMA_PERMUTED, delta=DN)


def test_sandrune_policy_fp_ple_conv_and_trailing_indexer():
    """SandRunes appends a 32-byte state_policy_fp after n_rot_v, inline Qwen4
    p_l (PLE conv1d) rows after r_l[il], and a trailing mem_idx KV section."""
    rng = np.random.default_rng(11)
    st = _state(F16, False, 0)
    st.policy_fp = bytes(range(32))
    kv_blob = ggml_state.emit(st)

    # Stock parser rejects policy_fp unless opted in.
    with pytest.raises((ValueError, KeyError)):
        ggml_state.parse(kv_blob, H, D, k_dim_order=rope.GGML_LLAMA_PERMUTED)

    back = ggml_state.parse(kv_blob, H, D, k_dim_order=rope.GGML_LLAMA_PERMUTED, has_policy_fp=True)
    assert back.policy_fp == st.policy_fp
    assert ggml_state.emit(back) == kv_blob

    # Qwen4 hybrid: inline p_l after layer 0 conv + trailing mem_idx (n_stream=1, cell_count=S)
    dn_ple = ggml_state.DeltaNet((0, 2), hk=2, hv=6, dk=8, dv=4, kernel=4, ple_layers=(0,))
    conv = {layer: rng.standard_normal(dn_ple.shapes["conv"]).astype(np.float32) for layer in dn_ple.layers}
    delta = {layer: rng.standard_normal(dn_ple.shapes["delta"]).astype(np.float32) for layer in dn_ple.layers}
    ple_payload = b"\x01\x02\x03\x04" * 16

    r, kv = dn_ple.hv // dn_ple.hk, 2 * dn_ple.hk * dn_ple.dk
    recr = [struct.pack("<IiIi", 1, S, 1, 0), struct.pack("<II", 0, 4)]
    for kind, src in (("conv", conv), ("delta", delta)):
        for layer in dn_ple.layers:
            x = src[layer]
            if kind == "conv":
                ll = np.empty((x.shape[1], x.shape[0]), np.float32)
                ll[:kv] = x[:, :kv].T
                for g in range(dn_ple.hk):
                    for j in range(r):
                        hf, tiled = kv + (g * r + j) * dn_ple.dv, kv + (j * dn_ple.hk + g) * dn_ple.dv
                        ll[tiled : tiled + dn_ple.dv] = x[:, hf : hf + dn_ple.dv].T
                recr += [struct.pack("<iQ", 0, ll.nbytes), ll.astype("<f4").tobytes()]
                if layer in dn_ple.ple_layers:
                    recr += [struct.pack("<Q", len(ple_payload)), ple_payload]
            else:
                ll = np.empty_like(x)
                for g in range(dn_ple.hk):
                    for j in range(r):
                        ll[j * dn_ple.hk + g] = x[g * r + j]
                recr += [struct.pack("<iQ", 0, ll.nbytes), ll.astype("<f4").tobytes()]

    mem_idx_suffix = struct.pack("<II", 1, S) + b"IDX_PAYLOAD_BYTES"
    full_blob = kv_blob + b"".join(recr) + mem_idx_suffix

    # Trailing indexer fails closed by default.
    with pytest.raises(ValueError, match="trailing"):
        ggml_state.parse(
            full_blob, H, D, k_dim_order=rope.GGML_LLAMA_PERMUTED, delta=dn_ple, has_policy_fp=True
        )

    parsed = ggml_state.parse(
        full_blob,
        H,
        D,
        k_dim_order=rope.GGML_LLAMA_PERMUTED,
        delta=dn_ple,
        has_policy_fp=True,
        allow_trailing_indexer=True,
    )
    assert parsed.policy_fp == st.policy_fp
    assert parsed.ple_states == [(0, ple_payload)]
    assert parsed.trailing_indexer == mem_idx_suffix
    got = {(layer, kind): x for layer, kind, x in parsed.states}
    for layer in dn_ple.layers:
        assert np.array_equal(got[layer, "conv"], conv[layer])
        assert np.array_equal(got[layer, "delta"], delta[layer])
