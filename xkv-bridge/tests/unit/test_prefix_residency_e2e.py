"""Prefix-resident handoffs at 16K-64K, end to end on real loopback sockets.

The agentic case (CoRE, arXiv:2612.16206): one shared conversation prefix stays
resident on the decode node as a single logical object, so a repeated request
streams only its tail (APP: only the read-only prefix is retained; per-request
tails are never cached). The test asserts strict 1.0 parity -- the resident-hit
sequence is byte-identical to a fresh full handoff of the same prompt -- with no
margin, tolerance, or relaxed gate.
"""

import errno
import json
import os
import socket
import threading
from contextlib import contextmanager

import numpy as np
import pytest

from xkv import costmodel, node, ssd_kv
from xkv.engines import ggml_state
from xkv.tensor import encode

L, H, D = 2, 2, 8  # small layer geometry; the token axis is what is under test
TAIL = 256  # the new turn; the n - TAIL shared prefix is the resident object


class PositionalPrefill:
    """A prefill engine whose KV depends on token position only.

    A shared prefix therefore hashes identically across different tails (as a
    causal engine's prefix KV does), and a tail spliced at the wrong offset
    cannot produce byte-identical arrays by accident. Every value is an integer
    below 2**23, exact in float32.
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
            np.ascontiguousarray(base.transpose(1, 0, 2) + layer * (1 << 22), dtype=np.float32) for layer in range(L)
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


@pytest.mark.parametrize("n", [16384, 32768, 65536])
def test_resident_prefix_streams_only_the_tail_and_assembles_byte_identically(tmp_path, n):
    shared = np.arange(n - TAIL, dtype=np.int64)
    ids_a = np.concatenate([shared, 1_000_000 + np.arange(TAIL)])
    ids_b = np.concatenate([shared, 2_000_000 + np.arange(TAIL)])  # same prefix, new turn
    with positional_server(tmp_path) as (engine, addr):
        cache: dict = {}
        s_miss: dict = {}
        miss, _ = node.fetch(addr, ids_a, prefix_tokens=len(shared), prefix_cache=cache, stats=s_miss)
        assert miss.desc.extra["prefix_hit"] is False and miss.desc.wire_start == 0
        assert engine.requests == [ids_a.tolist()]  # the node prefilled the whole prompt

        s_hit: dict = {}
        hit, _ = node.fetch(addr, ids_b, prefix_tokens=len(shared), prefix_cache=cache, stats=s_hit)
        d = hit.desc
        assert d.extra["prefix_hit"] is True and d.wire_start == len(shared)
        assert d.tail_offset_tokens == len(shared)
        # Exactly the tail crosses: every received byte is accounted for by the hit descriptor.
        assert s_hit["rx_bytes"] == costmodel.stream_bytes(d, node.CHUNK_TOKENS)
        assert s_hit["rx_bytes"] < s_miss["rx_bytes"] * (TAIL + 1024) / n  # ≈ tail fraction plus framing

        s_full: dict = {}
        full, _ = node.fetch(addr, ids_b, stats=s_full)  # reference: same prompt, whole handoff
        assert s_full["rx_bytes"] == costmodel.stream_bytes(full.desc, node.CHUNK_TOKENS)

        # Strict 1.0 parity: byte-identical token ids and assembled layer tensors.
        assert np.array_equal(hit.tokens, full.tokens)
        for a, b in zip(hit.k + hit.v, full.k + full.v, strict=True):
            assert _bytes(a) == _bytes(b)


@pytest.mark.parametrize("n", [16384, 32768, 65536])
def test_a_prefix_kept_on_disk_restores_byte_identically(tmp_path, n):
    shared = np.arange(n - TAIL, dtype=np.int64)
    ids_a = np.concatenate([shared, 1_000_000 + np.arange(TAIL)])
    ids_b = np.concatenate([shared, 2_000_000 + np.arange(TAIL)])
    store = ssd_kv.BlockStore(str(tmp_path), 64 * 1024)
    spill = ssd_kv.PrefixSpill(store)
    try:
        with positional_server(tmp_path) as (_engine, addr):
            cache: dict = {}
            node.fetch(addr, ids_a, prefix_tokens=len(shared), prefix_cache=cache, prefix_spill=spill)
            (kept,) = cache[addr].values()
            layers = kept.layers
            # Between requests the prefix holds no KV arrays in memory, only its pages on disk.
            assert isinstance(layers, ssd_kv.SpilledLayers)
            assert layers.nbytes >= 2 * L * H * len(shared) * D * 4 and store.used_pages * store.page >= layers.nbytes
            read0, wrote = store.bytes_read, store.bytes_written
            assert layers.nbytes <= wrote < store.used_pages * store.page

            s_hit: dict = {}
            hit, _ = node.fetch(addr, ids_b, prefix_tokens=len(shared), prefix_cache=cache, prefix_spill=spill,
                                stats=s_hit)
            assert hit.desc.extra["prefix_hit"] is True
            assert s_hit["rx_bytes"] == costmodel.stream_bytes(hit.desc, node.CHUNK_TOKENS)
            assert store.bytes_read - read0 == wrote  # each aligned layer payload read once
            assert store.bytes_written == wrote
            assert next(iter(cache[addr].values())) is kept

            full, _ = node.fetch(addr, ids_b)
            assert np.array_equal(hit.tokens, full.tokens)
            for a, b in zip(hit.k + hit.v, full.k + full.v, strict=True):
                assert _bytes(a) == _bytes(b)
    finally:
        spill.close()


def test_a_rewritten_prefix_is_kept_until_lru_eviction_frees_its_pages(tmp_path):
    n = 4096
    shared = np.arange(n - TAIL, dtype=np.int64)
    spill = ssd_kv.PrefixSpill(ssd_kv.BlockStore(str(tmp_path), 64 * 1024))
    try:
        with positional_server(tmp_path) as (_engine, addr):
            cache: dict = {}
            prompts = [np.concatenate([shared + i * n, np.arange(TAIL)])
                       for i in range(node.PREFIX_CACHE_SLOTS + 1)]
            node.fetch(addr, prompts[0], prefix_tokens=len(shared), prefix_cache=cache, prefix_spill=spill)
            one = spill.store.used_pages
            node.fetch(addr, prompts[1], prefix_tokens=len(shared), prefix_cache=cache, prefix_spill=spill)
            # The LRU keeps both rewritten prefixes: reusing the old one no longer costs a miss.
            assert len(cache[addr]) == 2 and spill.store.used_pages == 2 * one
            for prompt in prompts[2:]:
                node.fetch(addr, prompt, prefix_tokens=len(shared), prefix_cache=cache,
                           prefix_spill=spill)
            assert len(cache[addr]) == node.PREFIX_CACHE_SLOTS
            assert spill.store.used_pages == node.PREFIX_CACHE_SLOTS * one
    finally:
        spill.close()


def test_a_bad_disk_page_drops_the_snapshot_and_the_next_request_reseeds_it(tmp_path):
    n = 4096
    shared = np.arange(n - TAIL, dtype=np.int64)
    turn = [np.concatenate([shared, (i + 1) * 1_000_000 + np.arange(TAIL)]) for i in range(4)]
    spill = ssd_kv.PrefixSpill(ssd_kv.BlockStore(str(tmp_path), 64 * 1024))
    store = spill.store
    try:
        with positional_server(tmp_path) as (_engine, addr):
            cache: dict = {}
            node.fetch(addr, turn[0], prefix_tokens=len(shared), prefix_cache=cache, prefix_spill=spill)
            junk = ssd_kv.aligned(store.page)
            junk[:] = 0xAB
            os.pwrite(store.fd, junk, 0)
            with pytest.raises(ssd_kv.KVReadError, match="CRC-32"):
                node.fetch(addr, turn[1], prefix_tokens=len(shared), prefix_cache=cache, prefix_spill=spill)
            assert cache == {} and store.used_pages == 0
            miss, _ = node.fetch(addr, turn[2], prefix_tokens=len(shared), prefix_cache=cache, prefix_spill=spill)
            hit, _ = node.fetch(addr, turn[3], prefix_tokens=len(shared), prefix_cache=cache, prefix_spill=spill)
            assert miss.desc.extra["prefix_hit"] is False and hit.desc.extra["prefix_hit"] is True
            full, _ = node.fetch(addr, turn[3])
            assert all(_bytes(a) == _bytes(b) for a, b in zip(hit.k + hit.v, full.k + full.v, strict=True))
    finally:
        spill.close()


def test_a_full_disk_keeps_the_prefix_in_memory_and_the_request_succeeds(tmp_path, monkeypatch):
    n = 4096
    shared = np.arange(n - TAIL, dtype=np.int64)
    spill = ssd_kv.PrefixSpill(ssd_kv.BlockStore(str(tmp_path), 64 * 1024))
    write = spill.store.write

    def full(_parts):
        raise OSError(errno.ENOSPC, "No space left on device")

    try:
        with positional_server(tmp_path) as (_engine, addr):
            cache: dict = {}
            monkeypatch.setattr(spill.store, "write", full)
            node.fetch(addr, np.concatenate([shared, np.arange(TAIL)]), prefix_tokens=len(shared),
                       prefix_cache=cache, prefix_spill=spill)
            (kept,) = cache[addr].values()
            assert not isinstance(kept.layers, ssd_kv.SpilledLayers)
            monkeypatch.setattr(spill.store, "write", write)
            hit, _ = node.fetch(addr, np.concatenate([shared, 5 + np.arange(TAIL)]), prefix_tokens=len(shared),
                                prefix_cache=cache, prefix_spill=spill)
            assert hit.desc.extra["prefix_hit"] is True
            (kept,) = cache[addr].values()
            assert isinstance(kept.layers, ssd_kv.SpilledLayers)  # the disk took it once it had room
    finally:
        spill.close()


def test_tail_is_never_held_and_a_rewritten_prefix_is_kept_too(tmp_path):
    n = 16384
    shared = np.arange(n - TAIL, dtype=np.int64)
    other = np.concatenate([shared + n, np.arange(TAIL)])  # a rewritten prefix is unusable
    with positional_server(tmp_path) as (_engine, addr):
        cache: dict = {}
        node.fetch(addr, np.concatenate([shared, np.arange(TAIL)]), prefix_tokens=len(shared), prefix_cache=cache)
        node.fetch(addr, other, prefix_tokens=len(shared), prefix_cache=cache)
        # Multi-slot: the rewritten snapshot only leaves under LRU pressure, so both stay.
        assert len(cache[addr]) == 2
        s: dict = {}
        hit, _ = node.fetch(
            addr,
            np.concatenate([other[: len(shared)], 3_000_000 + np.arange(TAIL)]),
            prefix_tokens=len(shared),
            prefix_cache=cache,
            stats=s,
        )
        assert hit.desc.extra["prefix_hit"] is True
        assert s["rx_bytes"] == costmodel.stream_bytes(hit.desc, node.CHUNK_TOKENS)
        # The original conversation prefix still hits as well.
        again, _ = node.fetch(
            addr,
            np.concatenate([shared, 4_000_000 + np.arange(TAIL)]),
            prefix_tokens=len(shared),
            prefix_cache=cache,
        )
        assert again.desc.extra["prefix_hit"] is True
        assert again.desc.tail_offset_tokens == len(shared)
