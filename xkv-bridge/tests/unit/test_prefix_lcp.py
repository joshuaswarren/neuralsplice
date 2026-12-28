"""Block-aligned LCP prefix matching and the multi-slot LRU prefix cache.

A request whose prompt shares a block-aligned prefix of a cached snapshot slices
views of the stored KV at the aligned end, re-digests, and streams only the suffix.
And a receiver keeps PREFIX_CACHE_SLOTS snapshots per node, so turns from several
sessions reuse their own prefixes without evicting each other.
"""

import json
import socket
import threading
from contextlib import contextmanager

import numpy as np
import pytest

from xkv import costmodel, node, wire
from xkv.engines import ggml_state
from xkv.tensor import encode

L, H, D = 2, 2, 8  # small layer geometry; the token axis is what is under test
TAIL = 256

# The loopback cases below drive a real handoff through transport.send. CPython
# exposes socket.sendmsg on Unix only, so on Windows the staged sender takes its
# sendall fallback (xkv/transport.py:_sendmsg_all) instead of the sendmsg path
# these cases were written against; their timing and split-detection assumptions
# do not hold there (Cranot, #289). test_transport.py covers the fallback itself,
# so skip only the loopback cases and let the pure-numpy case above run everywhere.
REQUIRES_SENDMSG = pytest.mark.skipif(
    not hasattr(socket.socket, "sendmsg"),
    reason="loopback handoff pins the Unix sendmsg staged path; see test_transport for the Windows fallback",
)


@pytest.mark.parametrize(("stored", "request_ids", "cap", "expected"), [
    ([1, 2, 3], [1, 2, 3], 3, 3),  # no mismatch and a mismatch at zero both yield argmax 0
    ([1, 2, 3], [4, 5, 6], 3, 0),
    ([1, 2, 3], [1, 4, 5], 3, 1),
    ([1, 2, 3], [1, 2, 4], 3, 2),
    ([1, 2, 3], [1, 2, 4], 1, 1),
    ([1, 2], [1, 2, 3], 3, 2),
    ([1, 2, 3], [1, 2], 3, 2),
    ([1], [1], 0, 0),
])
def test_lcp_first_mismatch(stored, request_ids, cap, expected):
    snapshot = np.asarray(stored, dtype="<u4").tobytes()
    assert node._lcp_tokens(snapshot, np.asarray(request_ids, dtype="<u4"), cap) == expected


@pytest.mark.parametrize("at", [
    0, 254, 255, 256, 257, 1279, 1280, 5375, 5376, 21759, 21760, 65535, 87295, 87296,
    152831, 152832, 239999, None,
])
def test_lcp_long_prefix_is_exact_across_probe_boundaries(at):
    size = 240_000
    ids = (np.arange(size, dtype="<u4") | np.uint32(0xFEDC0000)).astype("<u4", copy=False)
    stored = ids.copy()
    if at is not None:
        # Only the last byte differs, so a byte-vs-token offset mixup fails.
        stored[at] ^= np.uint32(0x80000000)
    snapshot = stored.tobytes()
    common = size if at is None else at
    for cap in (255, 256, 257, 1024, 8192, 21760, 65536, size, size + 1):
        assert node._lcp_tokens(snapshot, ids, cap) == min(common, cap)
    assert node._lcp_tokens(snapshot, ids[:-1], size) == min(common, size - 1)
    assert node._lcp_tokens(snapshot[:-4], ids, size) == min(common, size - 1)


def test_advertise_maintains_first_long_tie_and_longest_choice():
    ids = np.arange(8192, dtype="<u4")
    wrong = ids.copy()
    wrong[257] ^= np.uint32(1)
    first = wire._Prefix((), ids[:4096].tobytes(), ())
    same = wire._Prefix((), ids[:4096].tobytes(), ())
    longer = wire._Prefix((), ids.tobytes(), ())
    entries = {
        ("model", "other"): wire._Prefix((), wrong.tobytes(), ()),
        ("model", "first"): first,
        ("model", "same"): same,
    }
    key, found = node._advertise(entries, ids, len(ids))
    assert key == ("model", "first")
    assert found is first
    entries[("model", "longer")] = longer
    key, found = node._advertise(entries, ids, len(ids))
    assert key == ("model", "longer")
    assert found is longer


class PositionalPrefill:
    """A prefill engine whose KV depends on token position only.

    A shared prefix therefore hashes identically across different tails (as a
    causal engine's prefix KV does), and a tail spliced at the wrong offset
    cannot produce byte-identical arrays by accident.
    """

    model_id = "positional"

    def __init__(self):
        self.requests: list = []

    def prefill(self, tokens):
        self.requests.append(tokens.tolist())
        n = len(tokens)
        pos = np.arange(n, dtype=np.int64)[:, None, None] * H * D
        base = pos + np.arange(H)[None, :, None] * D + np.arange(D)[None, None, :]  # [n, H, D]
        layers = [
            np.ascontiguousarray(base.transpose(1, 0, 2) + layer * (1 << 22), dtype=np.float32)
            for layer in range(L)
        ]
        ks = [encode(x, "f32") for x in layers]
        vs = [encode(x + (1 << 21), "f32") for x in layers]
        st = ggml_state.GgmlSeqState(0, np.arange(n, dtype=np.int32), False, 0, 0, ks, vs)
        return {"next": 7, "prefill_ms": 0.0, "export_ms": 0.0}, ggml_state.emit(st)


@contextmanager
def positional_server(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"num_hidden_layers": L, "num_key_value_heads": H, "head_dim": D, "rope_theta": 1e4,
                               "hidden_size": 64, "num_attention_heads": 4}))  # fmt: skip
    engine = PositionalPrefill()
    listener = socket.create_server(("127.0.0.1", 0))
    stop = threading.Event()
    t = threading.Thread(target=node.serve_prefill, args=(engine, str(cfg), listener), kwargs={"stop_event": stop})
    t.start()
    try:
        yield engine, listener.getsockname()
    finally:
        stop.set()
    t.join(timeout=10)
    assert not t.is_alive()


def _bytes(t) -> bytes:
    return b"".join(t.data[k].tobytes() for k in sorted(t.data))


@REQUIRES_SENDMSG
def test_lcp_salvages_a_block_aligned_partial_prefix(tmp_path):
    """A prompt sharing only part of a cached prefix still streams just its tail."""
    n, keep = 8192, 4608  # keep = 18 full 256-token blocks, below the cached 7936
    shared = np.arange(n - TAIL, dtype=np.int64)
    ids_a = np.concatenate([shared, 1_000_000 + np.arange(TAIL)])
    ids_b = np.concatenate([shared[:keep], 2_000_000 + np.arange(TAIL)])  # diverges at 4608
    with positional_server(tmp_path) as (_engine, addr):
        cache: dict = {}
        miss, _ = node.fetch(addr, ids_a, prefix_tokens=len(shared), prefix_cache=cache)
        assert miss.desc.extra["prefix_hit"] is False

        hit, _ = node.fetch(addr, ids_b, prefix_tokens=keep, prefix_cache=cache)
        d = hit.desc
        assert d.extra["prefix_hit"] is True and d.wire_start == keep
        assert d.tail_offset_tokens == keep

        full, _ = node.fetch(addr, ids_b)  # reference: same prompt, whole handoff
        assert np.array_equal(hit.tokens, full.tokens)
        for a, b in zip(hit.k + hit.v, full.k + full.v, strict=True):
            assert _bytes(a) == _bytes(b)


@REQUIRES_SENDMSG
def test_lcp_salvage_aligns_down_to_whole_blocks(tmp_path):
    """An LCP that ends inside a block salvages only complete blocks."""
    n, lcp, want = 8192, 4700, 4608
    shared = np.arange(n - TAIL, dtype=np.int64)
    ids_a = np.concatenate([shared, 1_000_000 + np.arange(TAIL)])
    ids_b = np.concatenate([shared[:lcp], 3_000_000 + np.arange(TAIL)])
    with positional_server(tmp_path) as (_engine, addr):
        cache: dict = {}
        node.fetch(addr, ids_a, prefix_tokens=len(shared), prefix_cache=cache)
        hit, _ = node.fetch(addr, ids_b, prefix_tokens=lcp, prefix_cache=cache)
        assert hit.desc.extra["prefix_hit"] is True
        assert hit.desc.tail_offset_tokens == want  # 4700 tokens shared, 4608 proven


@REQUIRES_SENDMSG
def test_lcp_prefers_the_longest_matching_snapshot(tmp_path):
    """Among several sessions' prefixes the deepest match wins."""
    shared_long = np.arange(6144, dtype=np.int64)
    shared_short = shared_long[:2048]
    ids_a = np.concatenate([shared_short, 1_000_000 + np.arange(TAIL)])
    ids_b = np.concatenate([shared_long, 2_000_000 + np.arange(TAIL)])
    ids_c = np.concatenate([shared_long, 3_000_000 + np.arange(TAIL)])
    with positional_server(tmp_path) as (_engine, addr):
        cache: dict = {}
        node.fetch(addr, ids_a, prefix_tokens=len(shared_short), prefix_cache=cache)
        node.fetch(addr, ids_b, prefix_tokens=len(shared_long), prefix_cache=cache)
        hit, _ = node.fetch(addr, ids_c, prefix_tokens=len(shared_long), prefix_cache=cache)
        assert hit.desc.extra["prefix_hit"] is True
        assert hit.desc.tail_offset_tokens == len(shared_long)  # not the 2048-token candidate


@REQUIRES_SENDMSG
def test_multi_session_reuse_and_lru_eviction(tmp_path):
    """Four sessions keep four resident prefixes; a fifth evicts the least recently used."""
    n = 4096
    bases = [np.arange(n - TAIL, dtype=np.int64) + i * n for i in range(node.PREFIX_CACHE_SLOTS + 1)]
    with positional_server(tmp_path) as (_engine, addr):
        cache: dict = {}
        for i, base in enumerate(bases[:node.PREFIX_CACHE_SLOTS]):
            ids = np.concatenate([base, (i + 1) * 1_000_000 + np.arange(TAIL)])
            node.fetch(addr, ids, prefix_tokens=len(base), prefix_cache=cache)
        assert len(cache[addr]) == node.PREFIX_CACHE_SLOTS

        # Every session replays: all four prefixes hit. Replaying the oldest seeded
        # session last makes it the most recently used, so bases[3] stays the LRU.
        for i, base in list(enumerate(bases[:node.PREFIX_CACHE_SLOTS]))[::-1]:
            ids = np.concatenate([base, (i + 9) * 1_000_000 + np.arange(TAIL)])
            hit, _ = node.fetch(addr, ids, prefix_tokens=len(base), prefix_cache=cache)
            assert hit.desc.extra["prefix_hit"] is True
            assert hit.desc.tail_offset_tokens == len(base)

        # A fifth session lands; bases[3]'s snapshot is the one evicted.
        node.fetch(addr, np.concatenate([bases[-1], 99_000_000 + np.arange(TAIL)]),
                   prefix_tokens=len(bases[-1]), prefix_cache=cache)
        assert len(cache[addr]) == node.PREFIX_CACHE_SLOTS
        miss, _ = node.fetch(addr, np.concatenate([bases[3], 88_000_000 + np.arange(TAIL)]),
                             prefix_tokens=len(bases[3]), prefix_cache=cache)
        assert miss.desc.extra["prefix_hit"] is False  # the evicted session starts over
        hit, _ = node.fetch(addr, np.concatenate([bases[0], 77_000_000 + np.arange(TAIL)]),
                            prefix_tokens=len(bases[0]), prefix_cache=cache)
        assert hit.desc.extra["prefix_hit"] is True  # the most recently used survived


@REQUIRES_SENDMSG
def test_no_shared_block_still_prefills_the_whole_prompt(tmp_path):
    """Below one shared block the request is a plain full handoff, not a wrong hit."""
    n = 4096
    shared = np.arange(n - TAIL, dtype=np.int64)
    ids_a = np.concatenate([shared, 1_000_000 + np.arange(TAIL)])
    # Same tail length but a divergent prefix: LCP is under one block.
    ids_b = np.concatenate([shared + n, 2_000_000 + np.arange(TAIL)])
    with positional_server(tmp_path) as (engine, addr):
        cache: dict = {}
        node.fetch(addr, ids_a, prefix_tokens=len(shared), prefix_cache=cache)
        miss, _ = node.fetch(addr, ids_b, prefix_tokens=len(shared), prefix_cache=cache)
        assert miss.desc.extra["prefix_hit"] is False and miss.desc.wire_start == 0
        assert engine.requests == [ids_a.tolist(), ids_b.tolist()]
        assert len(cache[addr]) == 2  # both sessions' prefixes are kept


@REQUIRES_SENDMSG
def test_a_partial_hit_leaves_the_full_snapshot_reusable(tmp_path):
    """Slicing for a shorter prompt does not trim the longer cached prefix."""
    n, keep = 8192, 4608
    shared = np.arange(n - TAIL, dtype=np.int64)
    ids_a = np.concatenate([shared, 1_000_000 + np.arange(TAIL)])
    ids_b = np.concatenate([shared[:keep], 2_000_000 + np.arange(TAIL)])
    ids_c = np.concatenate([shared, 3_000_000 + np.arange(TAIL)])  # the whole long prefix again
    with positional_server(tmp_path) as (_engine, addr):
        cache: dict = {}
        node.fetch(addr, ids_a, prefix_tokens=len(shared), prefix_cache=cache)
        node.fetch(addr, ids_b, prefix_tokens=keep, prefix_cache=cache)
        assert len(cache[addr]) == 2  # the sliced salvage joins the original snapshot
        hit, _ = node.fetch(addr, ids_c, prefix_tokens=len(shared), prefix_cache=cache)
        assert hit.desc.extra["prefix_hit"] is True
        assert hit.desc.tail_offset_tokens == len(shared)
        s: dict = {}
        full, _ = node.fetch(addr, ids_c, stats=s)
        assert s["rx_bytes"] == costmodel.stream_bytes(full.desc, node.CHUNK_TOKENS)
        assert np.array_equal(hit.tokens, full.tokens)
        for a, b in zip(hit.k + hit.v, full.k + full.v, strict=True):
            assert _bytes(a) == _bytes(b)


def test_the_loopback_cases_skip_only_where_sendmsg_is_missing():
    """The platform guard must be scoped, not a blanket module skip (Cranot, #289).

    The first-mismatch case is pure numpy and must keep running on every platform;
    only the loopback handoff cases depend on the Unix sendmsg staged path.
    """
    import inspect

    def _requires_sendmsg(fn):
        return any(getattr(m, "name", "") == "skipif" for m in getattr(fn, "pytestmark", []))

    namespace = globals()
    assert not _requires_sendmsg(namespace["test_lcp_first_mismatch"]), (
        "the pure-numpy first-mismatch case must run on Windows too")
    for name in ("test_lcp_salvages_a_block_aligned_partial_prefix",
                 "test_lcp_salvage_aligns_down_to_whole_blocks",
                 "test_lcp_prefers_the_longest_matching_snapshot",
                 "test_multi_session_reuse_and_lru_eviction",
                 "test_no_shared_block_still_prefills_the_whole_prompt",
                 "test_a_partial_hit_leaves_the_full_snapshot_reusable"):
        assert _requires_sendmsg(namespace[name]), f"{name} should carry the sendmsg guard"
