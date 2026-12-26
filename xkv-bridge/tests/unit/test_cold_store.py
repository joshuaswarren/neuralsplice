"""A shared prefix that answered a hit survives a restart of the decode node.

oxil (github.com/zach0028/oxil) keeps KV on NVMe across restarts: content-addressed entries, the
manifest written last, the digest verified before use, an LRU byte budget. These tests pin that
protocol for the shared prefix on real loopback sockets, with the positional prefill engine the
residency tests use, and assert strict 1.0 parity against a fresh full handoff of the same prompt.
"""

import http.client
import json
import os
import threading

import time
import numpy as np
import pytest
import test_prefix_residency_e2e as residency
from conftest import EchoDecoder

from xkv import cold_store, costmodel, node, service, ssd_kv, wire
from xkv.tensor import encode

N, TAIL = 4096, 256  # a small token axis: the restart is what is under test
SHARED = np.arange(N - TAIL, dtype=np.int64)
PEER = ("192.0.2.1", 8000)


def _prompt(tail_at: int, shared=SHARED) -> np.ndarray:
    return np.concatenate([shared, np.arange(tail_at, tail_at + TAIL, dtype=np.int64)])


def _same(a, b) -> None:
    """Strict 1.0 parity: byte-identical token ids and layer tensors."""
    assert np.array_equal(a.tokens, b.tokens)
    for x, y in zip(a.k + a.v, b.k + b.v, strict=True):
        assert residency._bytes(x) == residency._bytes(y)


def _hit_then_restart(tmp_path):
    """Two requests extend SHARED (the second is the hit that earns a durable copy); the store is
    closed and the directory returned."""
    directory = tmp_path / "cold"
    with residency.positional_server(tmp_path) as (_engine, addr):
        cache: dict = {}
        store = cold_store.ColdStore(str(directory))
        node.fetch(addr, _prompt(10_000), prefix_tokens=len(SHARED), prefix_cache=cache, cold_store=store)
        node.fetch(addr, _prompt(20_000), prefix_tokens=len(SHARED), prefix_cache=cache, cold_store=store)
        store.close()
    return directory


def _prefix(count: int, fill: float, layers: int = 2) -> wire._Prefix:
    kv = []
    for _ in range(layers):
        kv.append((encode(np.full((2, count, 8), fill, np.float32), "f32"),
                   encode(np.full((2, count, 8), -fill), "f32")))
    layout = (count, layers, ("f32", "f32"), 2, 8, 8, "hf", 10000.0, 0)
    return wire._Prefix(layout, np.arange(count, dtype="<u4").tobytes(), kv)


def _keep(store, prefix_hash: str, addr=PEER) -> None:
    assert store.remember(("model", prefix_hash), _prefix(64, 1.0), addr)
    store.settle()


def _newest(store) -> cold_store.Manifest:
    (m,) = store.scan().values()
    return m


def test_a_prefix_that_answered_a_hit_answers_the_first_request_after_a_restart(tmp_path):
    directory = tmp_path / "cold"
    with residency.positional_server(tmp_path) as (_engine, addr):
        before: dict = {}
        store = cold_store.ColdStore(str(directory))
        miss, _ = node.fetch(addr, _prompt(10_000), prefix_tokens=len(SHARED), prefix_cache=before, cold_store=store)
        assert miss.desc.extra["prefix_hit"] is False
        assert store.scan() == {}  # nothing is written before a second request extends it
        hit, _ = node.fetch(addr, _prompt(20_000), prefix_tokens=len(SHARED), prefix_cache=before, cold_store=store)
        assert hit.desc.extra["prefix_hit"] is True
        store.close()  # the write finished; the process ends

        entry = _newest(store)
        assert (entry.tokens, entry.addr) == (len(SHARED), addr) and entry.desc
        assert directory.joinpath(f"{entry.prefix_hash}.bin").stat().st_size == entry.nbytes

        # the restart: a new cache, a new store, the same directory
        after: dict = {}
        store = cold_store.ColdStore(str(directory))
        try:
            stats: dict = {}
            resumed, _ = node.fetch(addr, _prompt(30_000), prefix_tokens=len(SHARED), prefix_cache=after,
                                    cold_store=store, stats=stats)
            d = resumed.desc
            assert d.extra["prefix_hit"] is True and d.wire_start == len(SHARED)
            assert d.prefix_hash == entry.prefix_hash
            assert stats["rx_bytes"] == costmodel.stream_bytes(d, node.CHUNK_TOKENS)  # only the tail crossed
            full, _ = node.fetch(addr, _prompt(30_000))
            _same(resumed, full)
        finally:
            store.close()


def test_every_snapshot_kept_for_a_peer_is_offered_again_after_a_restart(tmp_path):
    directory = tmp_path / "cold"
    other = SHARED + 1_000_000  # a second conversation: the same length, different tokens
    with residency.positional_server(tmp_path) as (_engine, addr):
        cache: dict = {}
        store = cold_store.ColdStore(str(directory))
        for shared, tails in ((SHARED, (10_000, 20_000)), (other, (30_000, 40_000))):
            for tail_at in tails:
                node.fetch(addr, _prompt(tail_at, shared), prefix_tokens=len(SHARED), prefix_cache=cache,
                          cold_store=store)
        kept = {m.prefix_hash for m in store.scan().values()}
        assert len(kept) == 2
        store.close()

        cache, store = {}, cold_store.ColdStore(str(directory))
        try:
            for shared, tail_at in ((SHARED, 50_000), (other, 60_000)):
                hit, _ = node.fetch(addr, _prompt(tail_at, shared), prefix_tokens=len(SHARED), prefix_cache=cache,
                                    cold_store=store)
                assert hit.desc.extra["prefix_hit"] is True and hit.desc.prefix_hash in kept
                full, _ = node.fetch(addr, _prompt(tail_at, shared))
                _same(hit, full)
        finally:
            store.close()


def test_a_seeded_snapshot_still_salvages_whole_blocks_of_a_prompt_that_diverges_mid_prefix(tmp_path):
    keep = 10 * node.PREFIX_BLOCK_TOKENS  # the first ten blocks are shared; the rest of the prefix is new
    diverged = np.concatenate([SHARED[:keep], np.arange(7_000_000, 7_000_000 + N - keep, dtype=np.int64)])
    directory = _hit_then_restart(tmp_path)
    with residency.positional_server(tmp_path) as (_engine, addr):
        cache, store = {}, cold_store.ColdStore(str(directory))
        try:
            salvaged, _ = node.fetch(addr, diverged, prefix_tokens=len(SHARED), prefix_cache=cache, cold_store=store)
            d = salvaged.desc
            assert d.extra["prefix_hit"] is True and d.wire_start == keep and d.tail_offset_tokens == keep
            full, _ = node.fetch(addr, diverged)
            _same(salvaged, full)
        finally:
            store.close()


def test_a_seeded_prefix_also_answers_when_the_prefix_spill_keeps_it_on_disk(tmp_path):
    directory = _hit_then_restart(tmp_path)
    with residency.positional_server(tmp_path) as (_engine, addr):
        cache, store = {}, cold_store.ColdStore(str(directory))
        spill = ssd_kv.PrefixSpill(ssd_kv.BlockStore(str(tmp_path), 4096))
        try:
            hit, _ = node.fetch(addr, _prompt(30_000), prefix_tokens=len(SHARED), prefix_cache=cache,
                                cold_store=store, prefix_spill=spill)
            assert hit.desc.extra["prefix_hit"] is True
            (kept,) = cache[addr].values()
            assert isinstance(kept.layers, ssd_kv.SpilledLayers)  # the seeded copy was re-spilled, not lost
            full, _ = node.fetch(addr, _prompt(30_000))
            _same(hit, full)
        finally:
            spill.close()
            store.close()


def test_a_file_that_no_longer_matches_its_manifest_misses_instead_of_failing(tmp_path):
    directory = _hit_then_restart(tmp_path)
    store = cold_store.ColdStore(str(directory))
    store.close()
    entry = _newest(store)
    data = directory / f"{entry.prefix_hash}.bin"
    raw = bytearray(data.read_bytes())
    raw[4 + 4 * len(SHARED) + 64] ^= 0xFF  # one byte of the first layer's K
    data.write_bytes(raw)

    with residency.positional_server(tmp_path) as (_engine, addr):
        again: dict = {}
        store = cold_store.ColdStore(str(directory))
        try:
            seq, _ = node.fetch(addr, _prompt(30_000), prefix_tokens=len(SHARED), prefix_cache=again,
                                cold_store=store)
            assert seq.desc.extra["prefix_hit"] is False and seq.desc.wire_start == 0
            full, _ = node.fetch(addr, _prompt(30_000))
            _same(seq, full)
            assert store.scan() == {}  # dropped, so it cannot fail again after the next restart
        finally:
            store.close()


def test_a_cold_start_reads_manifests_only_and_sweeps_what_a_crash_left(tmp_path, monkeypatch):
    directory = tmp_path / "cold"
    store = cold_store.ColdStore(str(directory))
    _keep(store, "a" * 64)
    store.close()
    good = _newest(store)
    # a write that stopped before its manifest, a manifest whose data is gone, a temp file
    (directory / f"{'b' * 64}.bin").write_bytes((directory / f"{good.prefix_hash}.bin").read_bytes())
    (directory / f"{'c' * 64}.json").write_text((directory / f"{good.prefix_hash}.json").read_text())
    (directory / ".half-written.tmp").write_bytes(b"half a write")

    opened, real_open = [], open
    def spy(file, *args, **kwargs):
        opened.append(os.fspath(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(cold_store, "open", spy, raising=False)
    store = cold_store.ColdStore(str(directory))
    try:
        assert list(store.scan()) == [good.prefix_hash]
    finally:
        store.close()
    assert not [path for path in opened if path.endswith(".bin")]  # the data file is never opened
    leftovers = sorted(p.name for p in directory.iterdir())
    assert f"{good.prefix_hash}.bin" in leftovers and f"{good.prefix_hash}.json" in leftovers and ".lock" in leftovers
    assert ".half-written.tmp" in leftovers  # a dot-file that is not ours is now left alone too
    assert not any("bbbbbbbb" in name or "cccccccc" in name for name in leftovers)  # broken pairs still swept


def test_an_entry_whose_descriptor_no_longer_parses_costs_only_itself(tmp_path):
    store = cold_store.ColdStore(str(tmp_path))
    _keep(store, "a" * 64)
    store.close()
    path = store.manifest_file("a" * 64)
    blob = json.loads(path.read_text())
    blob["desc"] = "{not a descriptor"
    path.write_text(json.dumps(blob))
    store = cold_store.ColdStore(str(tmp_path))
    try:
        assert store.seed(PEER, {}) == set() and store.scan() == {}
    finally:
        store.close()


def test_the_budget_evicts_the_oldest_used_entry_and_never_one_a_seeded_prefix_maps(tmp_path):
    a, b, c = "a" * 64, "b" * 64, "c" * 64
    store = cold_store.ColdStore(str(tmp_path / "cold"))
    try:
        _keep(store, a, ("192.0.2.9", 1))
        _keep(store, b)
        later = store.manifest_file(b).stat().st_mtime + 10
        os.utime(store.manifest_file(a), (later, later))  # a was used again after b was written
        store.max_bytes = 2 * store.scan()[a].nbytes

        seeded: dict = {}
        assert store.seed(("192.0.2.9", 1), seeded) == {("model", a)}
        _keep(store, c)
        assert sorted(store.scan()) == [a, c]  # the oldest-used entry went; the mapped one stayed

        ssd_kv.release(next(iter(seeded[("192.0.2.9", 1)].values())))
        os.utime(store.manifest_file(a), (later - 20, later - 20))  # now a is the oldest-used and mapped by nobody
        _keep(store, "d" * 64)
        assert sorted(store.scan()) == [c, "d" * 64]
    finally:
        store.close()


def _busy_then_idle(addr, store) -> str:
    """Keep a busy prefix and then an idle one, 20 s and 10 s ago, and let the busy one answer again now.
    Returns the busy one's hash."""
    cache: dict = {}
    kept = []
    for age, shared in ((20, SHARED), (10, SHARED + 1_000_000)):
        for tail_at in (10_000, 20_000):
            seq, _ = node.fetch(addr, _prompt(tail_at, shared), prefix_tokens=len(SHARED), prefix_cache=cache,
                                cold_store=store)
        store.settle()
        written = time.time() - age
        os.utime(store.manifest_file(seq.desc.prefix_hash), (written, written))
        kept.append(seq.desc.prefix_hash)
    node.fetch(addr, _prompt(30_000), prefix_tokens=len(SHARED), prefix_cache=cache, cold_store=store)
    return kept[0]


def test_a_hit_marks_the_entry_used_so_the_budget_evicts_the_idle_one(tmp_path):
    with residency.positional_server(tmp_path) as (_engine, addr):
        store = cold_store.ColdStore(str(tmp_path / "cold"))
        try:
            busy = _busy_then_idle(addr, store)
            store.max_bytes = 2 * store.scan()[busy].nbytes
            _keep(store, "c" * 64)
            assert set(store.scan()) == {busy, "c" * 64}
        finally:
            store.close()


def test_a_restart_offers_the_prefix_used_last_not_the_one_written_last(tmp_path):
    directory = str(tmp_path / "cold")
    with residency.positional_server(tmp_path) as (_engine, addr):
        store = cold_store.ColdStore(directory)
        _busy_then_idle(addr, store)
        store.close()

        store = cold_store.ColdStore(directory)
        try:
            seq, _ = node.fetch(addr, _prompt(40_000), prefix_tokens=len(SHARED), prefix_cache={},
                                cold_store=store, cache_slots=1)
            assert seq.desc.extra["prefix_hit"] is True
        finally:
            store.close()


def test_a_write_that_would_cross_the_free_disk_floor_is_refused(tmp_path, capsys):
    root = tmp_path / "cold"
    store = cold_store.ColdStore(str(root), free_disk_floor=1 << 62)
    try:
        _keep(store, "a" * 64)
        assert store.scan() == {}
        assert "bytes would stay free" in capsys.readouterr().err
        assert [p.name for p in root.iterdir() if p.name.startswith(".")] == [".lock"]  # no half-written file stays
    finally:
        store.close()


def test_nothing_touches_a_prefix_while_its_copy_is_being_written(tmp_path, monkeypatch):
    store = cold_store.ColdStore(str(tmp_path / "cold"))
    entered, release, real = threading.Event(), threading.Event(), cold_store._layout

    def slow(pair):
        entered.set()
        assert release.wait(10)
        return real(pair)

    monkeypatch.setattr(cold_store, "_layout", slow)
    try:
        assert store.remember(("model", "a" * 64), _prefix(64, 1.0), PEER)  # queued, and the caller went on
        assert entered.wait(10)
        assert not list((tmp_path / "cold").glob("*.json"))
        settled = []
        t = threading.Thread(target=lambda: (store.settle(), settled.append(True)))
        t.start()
        t.join(0.2)
        assert not settled  # settle is what a request waits on before it reads the cache again
        release.set()
        t.join(10)
        assert settled and list(store.scan()) == ["a" * 64]
    finally:
        release.set()
        store.close()


def test_one_process_owns_a_directory(tmp_path):
    store = cold_store.ColdStore(str(tmp_path))
    with pytest.raises(ValueError, match="already in use"):
        cold_store.ColdStore(str(tmp_path))
    store.close()
    again = cold_store.ColdStore(str(tmp_path))
    again.close()
    assert again.scan() == {}


def test_layers_are_rebuilt_from_the_mapping_without_copying(tmp_path):
    store = cold_store.ColdStore(str(tmp_path))
    _keep(store, "a" * 64)
    cache: dict = {}
    assert store.seed(PEER, cache) == {("model", "a" * 64)}
    other: dict = {}
    # no entry of its own: another peer's is offered to a returning peer just the same
    assert store.seed(("198.51.100.2", 2), other) == {("model", "a" * 64)}
    (prefix,) = cache[PEER].values()
    layers = prefix.layers
    assert len(layers) == 2 and prefix.tokens == np.arange(64, dtype="<u4").tobytes()
    k, v = layers[0]
    assert k.data["x"].shape == (2, 64, 8)
    assert float(k.data["x"][0, 0, 0]) == 1.0 and float(v.data["x"][0, 0, 0]) == -1.0
    assert np.shares_memory(k.data["x"], layers[0][0].data["x"])
    assert [pair[0].data["x"].shape for pair in layers[1:]] == [(2, 64, 8)]
    with pytest.raises(IndexError):
        layers[2]
    ssd_kv.release(prefix)
    # released while a rebuilt tensor is still referenced: the view keeps its bytes, the object reads as empty
    assert len(layers) == 0 and float(k.data["x"][0, 0, 0]) == 1.0
    store.close()


def test_the_service_hands_its_cold_store_to_every_remote_request(prefill_node, tmp_path, monkeypatch):
    seen = []

    def stand_in(*args, **kwargs):
        seen.append(kwargs)
        return {"path": "remote", "tokens": [], "margins": [], "timings": {}}

    monkeypatch.setattr(node, "run_remote", stand_in)
    store = cold_store.ColdStore(str(tmp_path / "cold"))
    srv = service.Service(("127.0.0.1", 0), EchoDecoder(), "echo", allow_prefill=[prefill_node[1]],
                          require_admission=False, cold_store=store)
    t = threading.Thread(target=srv.serve_forever)
    t.start()
    srv.serving_thread = t.ident
    try:
        host, port = prefill_node[1]
        body = {"prompt": [1, 2, 3, 4, 5], "prefix_tokens": 4, "n_gen": 2, "prefill": f"{host}:{port}"}
        conn = http.client.HTTPConnection(*srv.server_address, timeout=30)
        conn.request("POST", "/v1/decode", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        assert r.status == 200 and json.loads(r.read())["path"] == "remote"
        conn.close()
        assert seen[-1]["cold_store"] is store and seen[-1]["prefix_cache"] is srv.prefix_cache
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=10)
        store.close()


def test_scan_never_touches_files_the_protocol_does_not_own(tmp_path):
    """The startup sweep must leave unrelated files (.keep, settings.json, model.bin) alone."""
    directory = tmp_path / "cold"
    directory.mkdir()
    keep = directory / ".keep"
    keep.write_bytes(b"")
    settings = directory / "settings.json"  # a json extension that is not a manifest of ours
    settings.write_text('{"unrelated": true}')
    model = directory / "model.bin"  # a bin extension that is not our data
    model.write_bytes(b"\x00" * 16)
    store = cold_store.ColdStore(str(directory))
    try:
        assert store.scan() == {}
        assert keep.exists() and settings.read_text() == '{"unrelated": true}' and model.stat().st_size == 16
    finally:
        store.close()


def test_a_corrupted_partial_degrades_to_a_cache_miss(tmp_path):
    """A truncated data file (digest mismatch) and a bad span in the manifest must
    both degrade to a cache miss at seed time - never KVReadError, never ValueError."""
    directory = tmp_path / "cold"
    store = cold_store.ColdStore(str(directory))
    _keep(store, "a" * 64)
    _keep(store, "b" * 64)
    store.close()

    # blocker 2: truncate one data file behind the store's back -> digest mismatch
    data = directory / ("a" * 64 + ".bin")  # explicit target: glob order is implementation detail
    with open(data, "r+b") as f:
        f.truncate(4)
    store = cold_store.ColdStore(str(directory))
    try:
        cache: dict = {}
        seeded = store.seed(PEER, cache)  # must not raise KVReadError
        assert len(seeded) == 1  # the truncated entry is dropped, the healthy one seeds
        for prefixes in cache.values():
            for prefix in prefixes.values():  # every seeded entry reads cleanly, no defect waiting
                prefix.layers.prefetch()
    finally:
        store.close()

    # blocker 3: a manifest whose span overflows its nbytes -> rejected at parse, cache miss.
    # Tamper first, then reopen: the restart story. (A live store trusts the index it built at
    # construction; scan() re-validates whatever it reads from disk.)
    import json as _json
    manifest = directory / ("b" * 64 + ".json")  # b survived phase 1 (a was truncated)
    blob = _json.loads(manifest.read_text())
    blob["spans"] = [[0, blob["nbytes"] + 999]]  # overflows: _read must refuse it
    manifest.write_text(_json.dumps(blob))
    store = cold_store.ColdStore(str(directory))
    try:
        cache: dict = {}
        seeded = store.seed(PEER, cache)  # must not raise ValueError
        assert seeded == set()  # b's manifest is refused; a was swept in phase 1; nothing else kept
    finally:
        store.close()


def test_a_missing_data_file_degrades_to_a_cache_miss_without_leaking(tmp_path):
    """A manifest whose data file is gone must not raise FileNotFoundError out of
    seeding, and must not leak the live key."""
    directory = tmp_path / "cold"
    store = cold_store.ColdStore(str(directory))
    _keep(store, "c" * 64)
    _keep(store, "d" * 64)
    store.close()
    (directory / ("c" * 64 + ".bin")).unlink()  # the data file vanishes behind the store's back
    store = cold_store.ColdStore(str(directory))
    try:
        cache: dict = {}
        seeded = store.seed(PEER, cache)  # must not raise FileNotFoundError
        assert ("model", "c" * 64) not in seeded
        assert ("model", "d" * 64) in seeded
        assert "c" * 64 not in store.scan()  # the ghost entry was swept, not left live
    finally:
        store.close()


def test_writer_temp_files_are_swept_and_foreign_ones_kept(tmp_path):
    """Startup sweeps the writer's .<64hex>.[manifest.]<8hex>.tmp names; a foreign .tmp survives."""
    directory = tmp_path / "cold"
    store = cold_store.ColdStore(str(directory))
    _keep(store, "a" * 64)
    store.close()
    good = _newest(store)
    tmp_data = directory / f".{good.prefix_hash}.1234abcd.tmp"
    tmp_manifest = directory / f".{good.prefix_hash}.manifest.beef00ff.tmp"
    foreign = directory / ".half-written.tmp"
    for path in (tmp_data, tmp_manifest, foreign):
        path.write_bytes(b"partial write")
    store = cold_store.ColdStore(str(directory))
    try:
        assert list(store.scan()) == [good.prefix_hash]
    finally:
        store.close()
    assert not tmp_data.exists() and not tmp_manifest.exists()
    assert foreign.exists()


def test_a_same_length_corrupted_partial_hit_degrades_to_a_full_fetch(tmp_path):
    """Same-length corruption surfaces inside the partial-hit slice, before the receive path can
    retry: the damaged snapshot must be evicted and the whole prompt fetched without error."""
    directory = _hit_then_restart(tmp_path)
    data = min((path for path in directory.iterdir() if path.name.endswith(".bin")),
               key=lambda path: path.stat().st_mtime)  # advertise walks seed order: oldest first
    store = cold_store.ColdStore(str(directory))
    manifest_sha = store.digest(data.stem)
    store.close()
    # the helper's writer thread may still be draining: corrupt until the bytes actually stick
    import hashlib as _h
    for _ in range(50):
        raw = bytearray(data.read_bytes())
        raw[20_000] ^= 0xFF  # a layer-record byte the partial slice re-reads; length unchanged
        data.write_bytes(bytes(raw))
        if _h.sha256(data.read_bytes()).hexdigest() != manifest_sha:
            break
        time.sleep(0.02)
    assert _h.sha256(data.read_bytes()).hexdigest() != manifest_sha  # the damage is on disk
    with residency.positional_server(tmp_path) as (_engine, addr):
        store = cold_store.ColdStore(str(directory))
        cache: dict = {}
        try:
            prompt = _prompt(30_000)
            seq, _ = node.fetch(addr, prompt, prefix_tokens=10 * 256, prefix_cache=cache,
                                cold_store=store)  # a partial claim: the slice must re-read the record
            assert seq.desc.extra["prefix_hit"] is False and seq.desc.wire_start == 0
            full, _ = node.fetch(addr, prompt)
            _same(seq, full)
            again, _ = node.fetch(addr, prompt, prefix_tokens=10 * 256, prefix_cache=cache,
                                  cold_store=store)
            _same(again, full)  # the evicted damaged copy cannot fail a second fetch
        finally:
            store.close()


def test_remember_returns_false_without_blocking_or_hanging_settle_when_queue_is_full(tmp_path, monkeypatch, capsys):
    """When the writer is busy and the queue holds _QUEUE entries, remember() must drop
    non-blockingly instead of waiting on disk I/O, must not leak an unqueued Event into
    settle(), and must allow the dropped prefix to be remembered once the queue drains."""
    a, b, c, d = "a" * 64, "b" * 64, "c" * 64, "d" * 64
    store = cold_store.ColdStore(str(tmp_path / "cold"))
    entered, release, real = threading.Event(), threading.Event(), cold_store._layout

    def slow(pair):
        entered.set()
        assert release.wait(10)
        return real(pair)

    monkeypatch.setattr(cold_store, "_layout", slow)
    try:
        assert store.remember(("model", a), _prefix(64, 1.0), PEER)
        assert entered.wait(10)  # writer dequeued `a` and is blocked mid-write
        assert store.remember(("model", b), _prefix(64, 1.0), PEER)
        assert store.remember(("model", c), _prefix(64, 1.0), PEER)  # queue now full (_QUEUE == 2)

        result: list[bool] = []
        t = threading.Thread(target=lambda: result.append(store.remember(("model", d), _prefix(64, 1.0), PEER)))
        t.start()
        t.join(5.0)
        assert not t.is_alive(), "remember() blocked instead of dropping when the writer queue was full"
        assert result == [False]
        assert "cold store busy" in capsys.readouterr().err

        release.set()
        settled = threading.Event()
        st = threading.Thread(target=lambda: (store.settle(), settled.set()))
        st.start()
        assert settled.wait(10.0), "settle() hung on an unqueued job after queue.Full"
        st.join(5.0)
        assert set(store.scan()) == {a, b, c}

        assert store.remember(("model", d), _prefix(64, 1.0), PEER)
        store.settle()
        assert set(store.scan()) == {a, b, c, d}
    finally:
        release.set()
        store.close()
