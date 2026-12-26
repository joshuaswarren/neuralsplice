"""The digest of a shared prefix hashes each tensor on its own, and nodes that predate it still work."""

import hashlib
import threading
from dataclasses import replace

import numpy as np
import pytest
import test_prefix_residency_e2e as residency
from test_prefix_lcp import REQUIRES_SENDMSG

from xkv import codecs, node, prefix_digest, rope, wire
from xkv.tensor import BF16, F8E4M3, MLX_AFFINE, Q8_0, EncodedTensor

L, H, N, END, D = 3, 2, 40, 24, 32
ASK = prefix_digest.NOTHING_HELD.hex()


def _tensor(encoding: str, seed: int) -> EncodedTensor:
    rng = np.random.default_rng(seed)
    raw = {
        BF16: lambda: {"x": rng.integers(0, 1 << 16, (H, N, D), "<u2")},
        F8E4M3: lambda: {"scale": rng.random(H, np.float32), "x": rng.integers(0, 256, (H, N, D), np.uint8)},
        Q8_0: lambda: {"d": rng.random((H, N, 1), np.float32).astype("<f2"),
                       "qs": rng.integers(-128, 128, (H, N, 1, 32), np.int8)},
        MLX_AFFINE: lambda: {"wq": rng.integers(0, 1 << 32, (H, N, D // 4), "<u4"),
                             "scales": rng.random((H, N, 1), np.float32), "biases": rng.random((H, N, 1), np.float32)},
    }[encoding]()
    params = {"group_size": 32, "bits": 8, "scale_dtype": "f32"} if encoding == MLX_AFFINE else {}
    return EncodedTensor(encoding, (H, N, D), rope.HF, 0, raw, params)


def _prefix(encoding: str):
    ks, vs = [_tensor(encoding, i) for i in range(L)], [_tensor(encoding, 100 + i) for i in range(L)]
    fmt = wire.format_of(ks[0])
    desc = wire.Descriptor("m", L, H, D, D, "split_half", 1e4, N, 0, fmt, fmt, 7, tail_offset_tokens=END)
    return desc, np.arange(N, dtype="<u4"), ks, vs


def _bytes(t: EncodedTensor) -> bytes:
    """The first END tokens as SPEC.md lays them out, without the wire writer."""
    if t.encoding == Q8_0:
        return codecs.q8_0_pack(t.data["d"][:, :END], t.data["qs"][:, :END]).tobytes()
    order = {MLX_AFFINE: ("wq", "scales", "biases")}.get(t.encoding, ("x",))
    head = t.data["scale"].tobytes() if t.encoding == F8E4M3 else b""
    return head + b"".join(t.data[name][:, :END].tobytes() for name in order)


@pytest.mark.parametrize("inline_bytes", [1 << 30, 0], ids=["inline", "threads"])
@pytest.mark.parametrize("encoding", [BF16, F8E4M3, Q8_0, MLX_AFFINE])
def test_it_is_the_digest_spec_md_describes(monkeypatch, encoding, inline_bytes):
    monkeypatch.setattr(prefix_digest, "_INLINE_BYTES", inline_bytes)
    monkeypatch.setattr(prefix_digest, "THREADS", 4)
    desc, ids, ks, vs = _prefix(encoding)
    layout = replace(desc, n_tokens=END, next_token=-1).to_json()
    root = hashlib.sha256(layout + ids[:END].tobytes())
    for k, v in zip(ks, vs, strict=True):
        root.update(hashlib.sha256(_bytes(k)).digest() + hashlib.sha256(_bytes(v)).digest())
    got = prefix_digest.compute(desc, ids, ks, vs, like=ASK)
    assert bytes.fromhex(got) == b"XKt1" + root.digest()[:28]
    # an untagged digest is answered with the one every older node computes
    kv = b"".join(_bytes(k) + _bytes(v) for k, v in zip(ks, vs, strict=True))
    old = hashlib.sha256(layout + ids[:END].tobytes() + kv)
    assert prefix_digest.compute(desc, ids, ks, vs, like="00" * 32) == old.hexdigest()


def test_it_covers_the_prefix_and_nothing_after_it():
    desc, ids, ks, vs = _prefix(BF16)
    digest = prefix_digest.compute(desc, ids, ks, vs, like=ASK)
    ks[1].data["x"][0, END, 0] ^= 1
    changed_tail = np.concatenate([ids[:END], ids[END:] + 1])
    assert prefix_digest.compute(replace(desc, next_token=9), changed_tail, ks, vs, like=ASK) == digest

    others = [
        prefix_digest.compute(desc, ids + 1, ks, vs, like=ASK),
        prefix_digest.compute(replace(desc, rope_theta=2e4), ids, ks, vs, like=ASK),
        prefix_digest.compute(desc, ids, vs, ks, like=ASK),
        prefix_digest.compute(desc, ids, ks[::-1], vs, like=ASK),
    ]
    vs[2].data["x"][1, END - 1, D - 1] ^= 1
    others.append(prefix_digest.compute(desc, ids, ks, vs, like=ASK))
    assert len({digest, *others}) == 6


def _predates_it(patch, side: str) -> None:
    """Make the node on one side of a loopback handoff the one from before this digest existed."""
    current, client = prefix_digest.compute, threading.get_ident()

    def compute(desc, tokens, ks, vs, like):
        if (threading.get_ident() == client) is (side == "decode"):
            return wire.prefix_digest(desc, tokens, ks, vs)
        return current(desc, tokens, ks, vs, like)

    patch.setattr(prefix_digest, "compute", compute)
    if side == "decode":
        patch.setattr(prefix_digest, "NOTHING_HELD", b"")


@REQUIRES_SENDMSG
@pytest.mark.parametrize("older", [None, "prefill", "decode"])
def test_nodes_of_different_versions_share_a_prefix(tmp_path, monkeypatch, older):
    if older:
        _predates_it(monkeypatch, older)
    shared, keep = np.arange(4096, dtype=np.int64), 2048
    turns = [np.concatenate([shared, np.arange(at, at + 256)]) for at in (10_000, 20_000)]
    branch = np.concatenate([shared[:keep], np.arange(30_000, 30_256)])  # leaves the conversation halfway
    with residency.positional_server(tmp_path) as (_engine, addr):
        cache: dict = {}
        for ids, claim, hit in ((turns[0], len(shared), False), (turns[1], len(shared), True), (branch, keep, True)):
            seq, _ = node.fetch(addr, ids, prefix_tokens=claim, prefix_cache=cache)
            assert seq.desc.extra["prefix_hit"] is hit and seq.desc.wire_start == (claim if hit else 0)
            assert prefix_digest.per_tensor(seq.desc.prefix_hash) is (older is None)
            full, _ = node.fetch(addr, ids)
            for a, b in zip(seq.k + seq.v, full.k + full.v, strict=True):
                assert residency._bytes(a) == residency._bytes(b)


@REQUIRES_SENDMSG
def test_a_prefix_kept_under_an_older_digest_still_hits(tmp_path, monkeypatch):
    shared = np.arange(4096, dtype=np.int64)
    with residency.positional_server(tmp_path) as (_engine, addr):
        cache: dict = {}
        with monkeypatch.context() as patch:
            _predates_it(patch, "decode")
            node.fetch(addr, np.append(shared, 1), prefix_tokens=len(shared), prefix_cache=cache)
        seq, _ = node.fetch(addr, np.append(shared, 2), prefix_tokens=len(shared), prefix_cache=cache)
        assert seq.desc.extra["prefix_hit"] is True and not prefix_digest.per_tensor(seq.desc.prefix_hash)
