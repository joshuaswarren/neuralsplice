"""Differential verification suite between Python xkv/wire.py and Lean 4 NeuralSplice.XkvWire.recognize.

Always runs all golden valid + adversarial smuggling vectors against Python xkv.wire.read.
When the Lean 4 oracle binary (formal/lean/.lake/build/bin/xkv-wire-oracle) or `lake` is present,
runs the exact same raw byte streams through the compiled Lean 4 recognizer and asserts 100%
decision parity (valid/reject agreement and exact WireErr classification).
Set XKV_REQUIRE_LEAN_ORACLE=1 to fail if the Lean oracle is unavailable.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import zlib
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from xkv import wire
from xkv.tensor import BF16, F8E4M3, F16, F32, Q8_0, encode, q8_0_to_mlx_affine

REPO_ROOT = Path(__file__).resolve().parents[3]
LEAN_DIR = REPO_ROOT / "formal" / "lean"
ORACLE_BIN = LEAN_DIR / ".lake" / "build" / "bin" / "xkv-wire-oracle"


@dataclass(frozen=True)
class DiffVector:
    name: str
    desc: wire.Descriptor
    raw: bytes
    expected_ok: bool
    expected_lean_err: str | None = None
    wire_start: int = 0
    prefix_cache_tokens: np.ndarray | None = None
    prefix_ks: list | None = None
    prefix_vs: list | None = None


def _fmt_to_oracle(fmt: wire.TensorFormat) -> str:
    if fmt.encoding != "mlx_affine":
        return fmt.encoding
    sb = {"f16": 2, "bf16": 2, "f32": 4}[fmt.scale_dtype]
    return f"mlx_affine:{fmt.group_size}:{fmt.bits}:{sb}"


def _oracle_line(vec: DiffVector) -> str:
    d = vec.desc
    if d.layer_formats:
        lf = ",".join(
            f"{_fmt_to_oracle(d.layer_format(0, i))}|{_fmt_to_oracle(d.layer_format(1, i))}"
            for i in range(d.n_layer)
        )
    else:
        lf = "-"
    sl = ",".join(str(x) for x in d.state_layers) if d.state_layers else "-"
    if d.state_shapes:
        ss = ",".join(
            f"{wire.STATE_KINDS.index(k)}:{4 * int(np.prod(s))}"
            for k, s in d.state_shapes.items()
        )
    else:
        ss = "-"
    hx = vec.raw.hex() if vec.raw else "-"
    return "\t".join([
        str(d.n_layer),
        str(d.n_head_kv),
        str(d.head_dim),
        str(d.head_dim_v),
        str(d.n_tokens),
        str(vec.wire_start),
        _fmt_to_oracle(d.k),
        _fmt_to_oracle(d.v),
        lf,
        sl,
        ss,
        hx,
    ])


def _make_desc(
    fmt: wire.TensorFormat,
    *,
    n_layer: int = 2,
    n_head_kv: int = 2,
    head_dim: int = 8,
    n_tokens: int = 8,
    kv_layers: list[int] | None = None,
    state_layers: list[int] | None = None,
    state_shapes: dict[str, list[int]] | None = None,
    layer_formats: list[wire.LayerFormats] | None = None,
    prefix_hash: str = "",
    tail_offset_tokens: int = 0,
    extra: dict | None = None,
) -> wire.Descriptor:
    return wire.Descriptor(
        model_id="diff-test",
        n_layer=n_layer,
        n_head_kv=n_head_kv,
        head_dim=head_dim,
        head_dim_v=head_dim,
        rope_style="split_half",
        rope_theta=1e6,
        n_tokens=n_tokens,
        pos0=0,
        k=fmt,
        v=fmt,
        next_token=7,
        kv_layers=kv_layers or [],
        state_layers=state_layers or [],
        state_shapes=state_shapes or {},
        layer_formats=layer_formats or [],
        prefix_hash=prefix_hash,
        tail_offset_tokens=tail_offset_tokens,
        extra=extra or {},
    )


def _encode_tensors(desc: wire.Descriptor, seed: int = 1):
    rng = np.random.default_rng(seed)
    ks, vs = [], []
    for layer in range(desc.n_layer):
        for which, out in ((wire.K, ks), (wire.V, vs)):
            fmt = desc.layer_format(which, layer)
            d = desc.head_dim if which == wire.K else desc.head_dim_v
            arr = rng.standard_normal((desc.n_head_kv, desc.n_tokens, d)).astype(np.float32)
            if fmt.encoding == F8E4M3:
                t = encode(arr, F8E4M3, scale=np.full(desc.n_head_kv, 0.5, np.float32))
            elif fmt.encoding == "mlx_affine":
                t = q8_0_to_mlx_affine(encode(arr, Q8_0), fmt.scale_dtype)
            else:
                t = encode(arr, fmt.encoding)
            out.append(t)
    return ks, vs


def _build_valid_stream(
    desc: wire.Descriptor,
    *,
    include_tokens: bool = True,
    empty_tokens: bool = False,
    chunk: int = 4,
    shuffle: bool = False,
    seed: int = 1,
) -> tuple[list[bytes], list, list, np.ndarray]:
    ks, vs = _encode_tensors(desc, seed=seed)
    toks = np.arange(desc.n_tokens, dtype=np.uint32)
    frames: list[bytes] = []
    w = wire.Writer(wire.collect(frames), desc)
    if include_tokens:
        w.tokens(np.array([], dtype=np.uint32) if empty_tokens else toks)
    start = desc.wire_start
    jobs = [
        (layer, which, a)
        for layer in range(desc.n_layer)
        for which in (wire.K, wire.V)
        for a in range(start, desc.n_tokens, chunk)
    ]
    if shuffle:
        perm = np.random.default_rng(seed + 100).permutation(len(jobs))
        jobs = [jobs[i] for i in perm]
    for layer, which, a in jobs:
        src = (ks if which == wire.K else vs)[layer]
        w.chunk(layer, which, a, wire.slice_tokens(src, a, min(a + chunk, desc.n_tokens)))
    for sl in desc.state_layers:
        for kind, shape in desc.state_shapes.items():
            w.state(sl, kind, np.zeros(shape, dtype=np.float32))
    w.end()
    return frames, ks, vs, toks


def _raw_frame(ftype: int, seq: int, payload: bytes, *, magic: bytes = wire.MAGIC, flags: int = 0, reserved: int = 0) -> bytes:
    return wire.FRAME.pack(magic, ftype, flags, reserved, seq, zlib.crc32(payload), len(payload)) + payload


def _build_corpus() -> list[DiffVector]:
    vectors: list[DiffVector] = []
    f16 = wire.TensorFormat(F16)
    d_base = _make_desc(f16)
    base_frames, base_ks, base_vs, base_toks = _build_valid_stream(d_base, chunk=4)
    base_raw = b"".join(base_frames)

    # --- 10 valid streams ---
    vectors.append(DiffVector("valid_f16_ordered", d_base, base_raw, True))

    shuf_frames, _, _, _ = _build_valid_stream(d_base, chunk=3, shuffle=True, seed=2)
    vectors.append(DiffVector("valid_f16_shuffled", d_base, b"".join(shuf_frames), True))

    d_f32 = _make_desc(wire.TensorFormat(F32), n_layer=1, n_tokens=4)
    f32_frames, _, _, _ = _build_valid_stream(d_f32, include_tokens=False, chunk=2)
    vectors.append(DiffVector("valid_f32_no_tokens", d_f32, b"".join(f32_frames), True))

    d_bf16 = _make_desc(wire.TensorFormat(BF16), n_layer=1, n_tokens=4)
    bf16_frames, _, _, _ = _build_valid_stream(d_bf16, empty_tokens=True, chunk=4)
    vectors.append(DiffVector("valid_bf16_empty_tokens", d_bf16, b"".join(bf16_frames), True))

    d_f8 = _make_desc(wire.TensorFormat(F8E4M3), n_layer=1, n_tokens=4)
    f8_frames, _, _, _ = _build_valid_stream(d_f8, chunk=2)
    vectors.append(DiffVector("valid_f8e4m3", d_f8, b"".join(f8_frames), True))

    d_q8 = _make_desc(wire.TensorFormat(Q8_0), n_layer=1, head_dim=32, n_tokens=4)
    q8_frames, _, _, _ = _build_valid_stream(d_q8, chunk=2)
    vectors.append(DiffVector("valid_q8_0", d_q8, b"".join(q8_frames), True))

    k8 = _make_desc(wire.TensorFormat("int8_per_token_head"), n_layer=1, head_dim=16, n_tokens=5)
    k8v4 = replace(k8, v=wire.TensorFormat("int4_per_token_head"), head_dim_v=8)
    frames, _, _, _ = _build_valid_stream(k8v4, chunk=2)
    vectors.append(DiffVector("valid_k8v4", k8v4, b"".join(frames), True))
    # A correct CRC cannot compensate for a missing V scale word.
    frames[5] = _raw_frame(wire.CHUNK_FRAME, 5, frames[5][wire.FRAME.size:-4])
    vectors.append(DiffVector("short_int4_row", k8v4, b"".join(frames), False, "badChunkLen"))

    d_mlx = _make_desc(
        wire.TensorFormat("mlx_affine", group_size=32, bits=8, scale_dtype="f16"),
        n_layer=1, head_dim=32, n_tokens=4,
    )
    mlx_frames, _, _, _ = _build_valid_stream(d_mlx, chunk=2)
    vectors.append(DiffVector("valid_mlx_affine_8b", d_mlx, b"".join(mlx_frames), True))

    d_hybrid = _make_desc(
        f16, n_layer=1, n_tokens=4, kv_layers=[1], state_layers=[0, 2],
        state_shapes={"conv": [2, 4], "delta": [2, 2, 2]},
    )
    hyb_frames, _, _, _ = _build_valid_stream(d_hybrid, chunk=2)
    vectors.append(DiffVector("valid_hybrid_state", d_hybrid, b"".join(hyb_frames), True))

    d_mixed = _make_desc(
        f16, n_layer=2, head_dim=32, n_tokens=4,
        layer_formats=[wire.LayerFormats(k=f16, v=f16), wire.LayerFormats(k=wire.TensorFormat(Q8_0), v=wire.TensorFormat(Q8_0))],
    )
    mix_frames, _, _, _ = _build_valid_stream(d_mixed, chunk=2)
    vectors.append(DiffVector("valid_mixed_layer_formats", d_mixed, b"".join(mix_frames), True))

    d_pref_seed = _make_desc(f16, n_layer=1, n_tokens=8, prefix_hash="deadbeef", tail_offset_tokens=4)
    _, pks, pvs, ptoks = _build_valid_stream(d_pref_seed, chunk=4, seed=9)
    d_pref_hit = _make_desc(
        f16, n_layer=1, n_tokens=8, prefix_hash="deadbeef", tail_offset_tokens=4,
        extra={"prefix_hit": True},
    )
    pref_frames, _, _, _ = _build_valid_stream(d_pref_hit, chunk=2, seed=9)
    vectors.append(DiffVector(
        "valid_prefix_hit_two_segment", d_pref_hit, b"".join(pref_frames), True,
        wire_start=4, prefix_cache_tokens=ptoks, prefix_ks=pks, prefix_vs=pvs,
    ))

    # --- 24 adversarial smuggling streams ---
    vectors.append(DiffVector(
        "adv_unknown_ftype_99", d_base,
        _raw_frame(99, 0, d_base.to_json()), False, "badHeader",
    ))
    vectors.append(DiffVector(
        "adv_bad_magic", d_base,
        _raw_frame(wire.DESCRIPTOR, 0, d_base.to_json(), magic=b"XKV2"), False, "badHeader",
    ))
    vectors.append(DiffVector(
        "adv_nonzero_flags", d_base,
        _raw_frame(wire.DESCRIPTOR, 0, d_base.to_json(), flags=1) + _raw_frame(wire.END, 1, b""),
        False, "badHeader",
    ))
    bad_res = bytearray(base_frames[2])
    bad_res[6] = 1  # reserved low byte in FRAME header
    vectors.append(DiffVector(
        "adv_nonzero_reserved", d_base,
        b"".join(base_frames[:2] + [bytes(bad_res)] + base_frames[3:]),
        False, "badHeader",
    ))
    d_dup = _make_desc(f16, n_tokens=16)
    dup_json = d_dup.to_json()
    vectors.append(DiffVector(
        "adv_dup_descriptor", d_dup,
        _raw_frame(wire.DESCRIPTOR, 0, dup_json) + _raw_frame(wire.DESCRIPTOR, 1, dup_json) + _raw_frame(wire.END, 2, b""),
        False, "duplicateDescriptor",
    ))
    vectors.append(DiffVector(
        "adv_no_descriptor_start", d_base,
        _raw_frame(wire.TOKENS, 0, np.arange(d_base.n_tokens, dtype="<u4").tobytes()) + _raw_frame(wire.END, 1, b""),
        False, "needDescriptor",
    ))
    vectors.append(DiffVector(
        "adv_dup_tokens", d_base,
        base_frames[0] + base_frames[1] + _raw_frame(wire.TOKENS, 2, np.arange(d_base.n_tokens, dtype="<u4").tobytes())
        + _raw_frame(wire.END, 3, b""),
        False, "unexpectedTokens",
    ))
    # Late TOKENS after CHUNK
    late_tok_frames = [
        base_frames[0],
        _raw_frame(wire.CHUNK_FRAME, 1, base_frames[2][wire.FRAME.size:]),
        _raw_frame(wire.TOKENS, 2, np.arange(d_base.n_tokens, dtype="<u4").tobytes()),
        _raw_frame(wire.END, 3, b""),
    ]
    vectors.append(DiffVector("adv_late_tokens_after_chunk", d_base, b"".join(late_tok_frames), False, "unexpectedTokens"))

    # Late TOKENS after STATE
    st_payload = wire.STATE_HEAD.pack(0, 0) + np.zeros((2, 4), dtype="<f4").tobytes()
    late_tok_state = [
        _raw_frame(wire.DESCRIPTOR, 0, d_hybrid.to_json()),
        _raw_frame(wire.STATE, 1, st_payload),
        _raw_frame(wire.TOKENS, 2, np.arange(d_hybrid.n_tokens, dtype="<u4").tobytes()),
        _raw_frame(wire.END, 3, b""),
    ]
    vectors.append(DiffVector("adv_late_tokens_after_state", d_hybrid, b"".join(late_tok_state), False, "unexpectedTokens"))

    vectors.append(DiffVector(
        "adv_bad_tokens_len", d_base,
        base_frames[0] + _raw_frame(wire.TOKENS, 1, np.arange(d_base.n_tokens - 1, dtype="<u4").tobytes())
        + _raw_frame(wire.END, 2, b""),
        False, "badTokensLen",
    ))
    vectors.append(DiffVector(
        "adv_nonmonotonic_seq", d_base,
        b"".join(base_frames[:2] + [base_frames[3], base_frames[2]] + base_frames[4:]),
        False, "badHeader",
    ))
    flipped = bytearray(base_raw)
    flipped[len(base_frames[0]) + len(base_frames[1]) + wire.FRAME.size + wire.CHUNK.size] ^= 0x01
    vectors.append(DiffVector("adv_bad_crc", d_base, bytes(flipped), False, "badCrc"))

    over_cap = wire.FRAME.pack(wire.MAGIC, wire.CHUNK_FRAME, 0, 0, 1, 0, 1 << 30)
    vectors.append(DiffVector("adv_payload_len_over_cap", d_base, base_frames[0] + over_cap, False, "badHeader"))

    end_seq = len(base_frames) - 1
    vectors.append(DiffVector(
        "adv_nonempty_end", d_base,
        b"".join(base_frames[:-1]) + _raw_frame(wire.END, end_seq, b"abcd"),
        False, "badHeader",
    ))
    vectors.append(DiffVector(
        "adv_trailing_byte_after_end", d_base,
        base_raw + b"\x00", False, "trailingBytes",
    ))
    vectors.append(DiffVector(
        "adv_trailing_frame_after_end", d_base,
        base_raw + _raw_frame(wire.END, len(base_frames), b""), False, "trailingBytes",
    ))
    vectors.append(DiffVector(
        "adv_truncated_missing_end", d_base,
        b"".join(base_frames[:-1]), False, "truncated",
    ))
    vectors.append(DiffVector(
        "adv_truncated_mid_header", d_base,
        base_raw[:-5], False, "truncated",
    ))
    # CHUNK_HEAD res0 != 0
    bad_ch_pay = bytearray(base_frames[2][wire.FRAME.size:])
    bad_ch_pay[5] = 1  # res0 in CHUNK_HEAD (<IBBHII)
    vectors.append(DiffVector(
        "adv_chunk_res0_nonzero", d_base,
        base_frames[0] + base_frames[1] + _raw_frame(wire.CHUNK_FRAME, 2, bytes(bad_ch_pay)) + _raw_frame(wire.END, 3, b""),
        False, "badChunkHead",
    ))
    # CHUNK_HEAD layer == n_layer (out of bounds)
    oob_ch_pay = wire.CHUNK.pack(d_base.n_layer, wire.K, 0, 0, 0, 4) + bytes(wire.payload_bytes(f16, 2, 4, 8))
    vectors.append(DiffVector(
        "adv_chunk_layer_oob", d_base,
        base_frames[0] + _raw_frame(wire.CHUNK_FRAME, 1, oob_ch_pay) + _raw_frame(wire.END, 2, b""),
        False, "badChunkHead",
    ))
    # CHUNK_HEAD token_count == 0
    zero_ch_pay = wire.CHUNK.pack(0, wire.K, 0, 0, 0, 0)
    vectors.append(DiffVector(
        "adv_chunk_zero_tokens", d_base,
        base_frames[0] + _raw_frame(wire.CHUNK_FRAME, 1, zero_ch_pay) + _raw_frame(wire.END, 2, b""),
        False, "badChunkHead",
    ))
    # Cancelling gap + overlap: [(0, 2), (2, 2), (2, 2), (6, 2)] covers 8 tokens total with gap [4,6) & overlap [2,4)
    d_one = _make_desc(f16, n_layer=1, n_tokens=8)
    ks1, vs1 = _encode_tensors(d_one, seed=3)
    gap_frames: list[bytes] = []
    w_gap = wire.Writer(wire.collect(gap_frames), d_one)
    for a, t in ((0, 2), (2, 2), (2, 2), (6, 2)):
        w_gap.chunk(0, wire.K, a, wire.slice_tokens(ks1[0], a, a + t))
    w_gap.chunk(0, wire.V, 0, vs1[0])
    w_gap.end()
    vectors.append(DiffVector("adv_cancelling_gap_and_overlap", d_one, b"".join(gap_frames), False, "badTiling"))

    # Duplicate STATE frame
    dup_st = [
        _raw_frame(wire.DESCRIPTOR, 0, d_hybrid.to_json()),
        _raw_frame(wire.STATE, 1, st_payload),
        _raw_frame(wire.STATE, 2, st_payload),
        _raw_frame(wire.END, 3, b""),
    ]
    vectors.append(DiffVector("adv_dup_state", d_hybrid, b"".join(dup_st), False, "badState"))

    # Missing STATE before END (all KV chunks present, states omitted)
    miss_st_frames: list[bytes] = []
    hks, hvs = _encode_tensors(d_hybrid, seed=4)
    w_miss = wire.Writer(wire.collect(miss_st_frames), d_hybrid)
    w_miss.layer(0, hks[0], hvs[0], 4)
    w_miss.end()
    vectors.append(DiffVector("adv_missing_state", d_hybrid, b"".join(miss_st_frames), False, "missingState"))

    return vectors


CORPUS = _build_corpus()


def _python_accepts(vec: DiffVector) -> bool:
    cache = None
    if vec.wire_start > 0:
        assert vec.prefix_cache_tokens is not None and vec.prefix_ks is not None and vec.prefix_vs is not None
        seed_desc = _make_desc(
            vec.desc.k,
            n_layer=vec.desc.n_layer,
            n_head_kv=vec.desc.n_head_kv,
            head_dim=vec.desc.head_dim,
            n_tokens=vec.desc.n_tokens,
            prefix_hash=vec.desc.prefix_hash,
            tail_offset_tokens=vec.desc.tail_offset_tokens,
        )
        seed_frames: list[bytes] = []
        w = wire.Writer(wire.collect(seed_frames), seed_desc)
        w.tokens(vec.prefix_cache_tokens)
        for i in range(seed_desc.n_layer):
            w.layer(i, vec.prefix_ks[i], vec.prefix_vs[i], seed_desc.n_tokens)
        w.end()
        cache = {}
        wire.read(b"".join(seed_frames), prefix_cache=cache)
    try:
        wire.read(vec.raw, prefix_cache=cache)
        return True
    except ValueError:
        return False


def _ensure_lean_oracle() -> Path | None:
    if ORACLE_BIN.is_file():
        return ORACLE_BIN
    lake = shutil.which("lake")
    if not lake:
        elan_lake = Path.home() / ".elan" / "bin" / "lake"
        lake = str(elan_lake) if elan_lake.is_file() else None
    if not lake or not (LEAN_DIR / "XkvWireOracle.lean").is_file():
        return None
    subprocess.run([lake, "--no-ansi", "build", "xkv-wire-oracle"], cwd=LEAN_DIR, check=True)
    return ORACLE_BIN if ORACLE_BIN.is_file() else None


@pytest.mark.parametrize("vec", CORPUS, ids=[v.name for v in CORPUS])
def test_python_wire_matches_golden_corpus(vec: DiffVector):
    assert _python_accepts(vec) is vec.expected_ok


def test_lean_xkv_wire_oracle_matches_python_on_all_vectors():
    oracle = _ensure_lean_oracle()
    if oracle is None:
        if os.environ.get("XKV_REQUIRE_LEAN_ORACLE") == "1":
            pytest.fail("Lean xkv-wire-oracle binary unavailable with XKV_REQUIRE_LEAN_ORACLE=1")
        pytest.skip("Lean 4 toolchain (lake) not installed in this environment")

    stdin_data = "\n".join(_oracle_line(v) for v in CORPUS) + "\n"
    proc = subprocess.run([str(oracle)], input=stdin_data, text=True, capture_output=True, check=True)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == len(CORPUS), f"oracle returned {len(lines)} lines for {len(CORPUS)} vectors"

    for vec, verdict in zip(CORPUS, lines, strict=True):
        py_ok = _python_accepts(vec)
        lean_ok = verdict == "OK"
        assert lean_ok is py_ok is vec.expected_ok, (
            f"differential mismatch on {vec.name}: python={py_ok}, lean={verdict!r}, expected={vec.expected_ok}"
        )
        if not vec.expected_ok:
            assert verdict == f"ERR {vec.expected_lean_err}", (
                f"unexpected Lean error on {vec.name}: got {verdict!r}, want ERR {vec.expected_lean_err}"
            )
