import errno
import itertools
import os
import zlib

import numpy as np
import pytest

from xkv import rope, ssd_kv, wire
from xkv.tensor import BF16, F8E4M3, F16, F32, Q8_0, encode, q8_0_to_mlx_affine


@pytest.fixture
def store(tmp_path):
    s = ssd_kv.BlockStore(str(tmp_path), 4 * ssd_kv.ALIGN)
    yield s
    s.close()


def test_the_file_has_no_name_and_holds_bytes_exactly(tmp_path, store):
    assert os.listdir(tmp_path) == []
    rng = np.random.default_rng(0)
    for n in (0, 1, 4095, 4096, 4 * 4096, 4 * 4096 + 1, 3 * 4 * 4096 + 17):
        blob = rng.integers(0, 256, n, dtype=np.uint8)
        rec = store.write([blob[: n // 3], blob[n // 3 :]])
        assert rec.nbytes == n and len(rec.pages) == -(-n // store.page)
        assert store.read(rec).tobytes() == blob.tobytes()


def test_freed_pages_are_reused_lowest_first(store):
    a = store.write([bytes(3 * store.page)])
    b = store.write([bytes(store.page)])
    store.free(a)
    c = store.write([b"x" * (2 * store.page)])
    assert c.pages == a.pages[:2] and store.file_pages == 4 and store.used_pages == 3
    assert store.read(b).tobytes() == bytes(store.page)


def test_only_the_final_run_is_trimmed_when_reusing_fragmented_pages(tmp_path, monkeypatch):
    a = ssd_kv.ALIGN
    store = ssd_kv.BlockStore(str(tmp_path), 4 * a, direct=False)
    try:
        first = store.write([b"\xff" * store.page])
        middle = store.write([b"\xbb" * store.page])
        last = store.write([b"\xff" * store.page])
        store.free(first)
        store.free(last)

        calls = []
        io = store._io

        def trace(call, buf, off):
            calls.append((len(buf), off))
            io(call, buf, off)

        monkeypatch.setattr(store, "_io", trace)
        # Fill the first run, then use just over one block of the second.
        blob = b"\x77" * (store.page + a + 1)
        before = store.bytes_written
        rec = store.write([blob])
        assert rec.pages == (0, 2)
        assert calls == [(store.page, 0), (2 * a, 2 * store.page)]
        assert store.bytes_written - before == store.page + 2 * a
        calls.clear()
        assert store.read(rec).tobytes() == blob
        assert calls == [(store.page, 0), (2 * a, 2 * store.page)]
        assert store.bytes_read == store.page + 2 * a
        # The last transferred block is zero-padded even on a reused page.
        # Its untransferred suffix is neither read nor overwritten.
        raw = os.pread(store.fd, store.page, 2 * store.page)
        assert raw == b"\x77" * (a + 1) + bytes(a - 1) + b"\xff" * (2 * a)
        assert store.read(middle).tobytes() == b"\xbb" * store.page
    finally:
        store.close()


def test_a_changed_page_fails_its_crc(store):
    rec = store.write([b"kv" * 3000])
    bad = ssd_kv.aligned(store.page)
    bad[:] = 7
    os.pwrite(store.fd, bad, rec.pages[0] * store.page)  # aligned, so it also passes O_DIRECT
    with pytest.raises(ssd_kv.KVReadError, match="CRC-32"):
        store.read(rec)


def test_short_transfers_continue_and_a_stalled_one_raises(store):
    buf = ssd_kv.aligned(10)
    got = []

    def one_byte(_fd, mv, off):
        mv[0] = off
        got.append(off)
        return 1

    store._io(one_byte, buf, 100)
    assert got == list(range(100, 110)) and buf.tolist() == got
    with pytest.raises(OSError, match="stopped at byte 7"):
        store._io(lambda *_: 0, buf, 7)


def test_page_size_must_be_aligned(tmp_path):
    for bad in (0, 1000, 4096 + 512):
        with pytest.raises(ValueError):
            ssd_kv.BlockStore(str(tmp_path), bad)


def _tensors():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 37, 64)).astype(np.float32)
    q8 = encode(x, Q8_0)
    return [
        encode(x, F32),
        encode(x, F16, hadamard=64),
        encode(x, BF16, dim_order=rope.GGML_LLAMA_PERMUTED),
        encode(x, F8E4M3, scale=np.array([0.5, 1.0, 2.0], np.float32)),
        q8,
        q8_0_to_mlx_affine(q8),
    ]


def _same(a, b) -> bool:
    return (wire.format_of(a) == wire.format_of(b) and a.shape == b.shape and sorted(a.data) == sorted(b.data)
            and all(a.data[k].dtype == b.data[k].dtype and a.data[k].tobytes() == b.data[k].tobytes()
                    for k in a.data)
            and a.params.keys() == b.params.keys())


def test_every_encoding_comes_back_byte_for_byte(store):
    ts = _tensors()
    layers = [(ts[i], ts[-1 - i]) for i in range(len(ts))]
    spill = ssd_kv.PrefixSpill(store)
    on_disk = spill.spill(wire._Prefix(("layout",), b"ids", layers))
    assert on_disk.layout == ("layout",) and on_disk.tokens == b"ids" and len(on_disk.layers) == len(layers)
    for got, want in zip(on_disk.layers, layers, strict=True):
        assert _same(got[0], want[0]) and _same(got[1], want[1])
        np.testing.assert_array_equal(got[0].decode(), want[0].decode())
    assert _same(on_disk.layers[-1][1], layers[-1][1])


def test_read_ahead_stays_within_depth_and_release_frees_every_page(store):
    x = encode(np.arange(2 * 16 * 8, dtype=np.float32).reshape(2, 16, 8), F32)
    layers = [(x, x)] * 5
    spill = ssd_kv.PrefixSpill(store, depth=2)
    on_disk = spill.spill(wire._Prefix((), b"", layers)).layers
    assert isinstance(on_disk, ssd_kv.SpilledLayers)
    before = store.bytes_read
    on_disk.prefetch()
    assert sorted(on_disk._ahead) == [0, 1]
    for i in range(5):
        assert _same(on_disk[i][0], x)
        assert len(on_disk._ahead) <= 2 and all(j > i for j in on_disk._ahead)
    assert store.bytes_read - before == 5 * ssd_kv.ALIGN  # one read per layer, none repeated
    on_disk.prefetch()
    on_disk.release()
    assert store.used_pages == 0 and on_disk._ahead == {}
    spill.close()


def test_without_read_ahead_nothing_is_read_until_asked(store):
    x = encode(np.ones((1, 4, 4), np.float32), F32)
    on_disk = ssd_kv.PrefixSpill(store, depth=0).spill(wire._Prefix((), b"", [(x, x)] * 3)).layers
    assert isinstance(on_disk, ssd_kv.SpilledLayers)
    on_disk.prefetch()
    assert store.bytes_read == 0 and _same(on_disk[2][1], x) and store.bytes_read == ssd_kv.ALIGN


def test_a_failed_spill_frees_what_it_wrote(store, monkeypatch):
    x = encode(np.ones((1, 4, 4), np.float32), F32)
    write = store.write
    calls = []

    def fail_third(parts):
        calls.append(1)
        if len(calls) == 3:
            raise OSError(28, "No space left on device")
        return write(parts)

    monkeypatch.setattr(store, "write", fail_third)
    with pytest.raises(OSError):
        ssd_kv.PrefixSpill(store).spill(wire._Prefix((), b"", [(x, x)] * 4))
    assert store.used_pages == 0


def test_the_crc_is_verified_in_16_mib_windows_and_names_the_bad_one(tmp_path, monkeypatch):
    """The record CRC-32 is folded in 16 MiB windows with a CRC per window, so a
    corrupt read names the window that differs."""
    monkeypatch.setattr(ssd_kv, "CRC_CHUNK", 64)
    store = ssd_kv.BlockStore(str(tmp_path), 4 * ssd_kv.ALIGN)
    try:
        blob = np.arange(200, dtype=np.uint8)
        rec = store.write([blob.tobytes()])
        assert rec.crc == zlib.crc32(blob.tobytes())
        assert list(rec.chunk_crcs) == [zlib.crc32(blob[at : at + 64].tobytes()) for at in range(0, 200, 64)]
        assert store.read(rec).tobytes() == blob.tobytes()
        page = ssd_kv.aligned(len(rec.pages) * store.page)
        page[: rec.nbytes] = blob
        page[130] ^= 1  # window 2 covers bytes 128..191
        for i, first, count in ssd_kv._runs(rec.pages):
            store._io(os.pwrite, page[i * store.page : (i + count) * store.page], first * store.page)
        with pytest.raises(ssd_kv.KVReadError, match="window 2 at byte 128"):
            store.read(rec)
    finally:
        store.close()


def test_a_write_refuses_to_cross_the_two_gib_free_disk_floor(tmp_path, monkeypatch):
    """Before writing, the spill checks that the write leaves the filesystem at
    least 2 GiB free; a refused write allocates nothing."""
    store = ssd_kv.BlockStore(str(tmp_path), 4 * ssd_kv.ALIGN)
    try:
        assert store.free_floor == ssd_kv.FREE_DISK_FLOOR == 2 << 30
        assert ssd_kv._free_disk_bytes(str(tmp_path)) > 0
        n = 3 * store.page
        monkeypatch.setattr(ssd_kv, "_free_disk_bytes", lambda _d: store.free_floor + n - 1)
        with pytest.raises(ssd_kv.KVWriteError, match="floor"):
            store.write([bytes(n)])
        assert store.used_pages == 0 and store.file_pages == 0 and store.bytes_written == 0
        monkeypatch.setattr(ssd_kv, "_free_disk_bytes", lambda _d: store.free_floor + n)
        rec = store.write([bytes(n)])
        assert store.used_pages == len(rec.pages) and store.read(rec).tobytes() == bytes(n)
    finally:
        store.close()


def test_disk_floor_accounts_for_alignment_but_not_unused_page_tail(store, monkeypatch):
    def budget(n):
        monkeypatch.setattr(ssd_kv, "_free_disk_bytes", lambda _d: store.free_floor + n)

    budget(ssd_kv.ALIGN - 1)
    with pytest.raises(ssd_kv.KVWriteError, match="floor"):
        store.write([b"x"])
    assert store.file_pages == 0 and store.bytes_written == 0
    budget(ssd_kv.ALIGN)
    rec = store.write([b"x"])
    assert store.bytes_written == ssd_kv.ALIGN
    assert os.fstat(store.fd).st_size == ssd_kv.ALIGN
    assert store.read(rec).tobytes() == b"x"


def test_a_spill_that_hits_the_disk_floor_frees_its_earlier_layers(store, monkeypatch):
    x = encode(np.ones((1, 4, 4), np.float32), F32)
    write, calls = store.write, []

    def floor(parts):
        calls.append(1)
        if len(calls) == 3:
            raise ssd_kv.KVWriteError(errno.ENOSPC, "KV spill refuses: the write would cross the floor")
        return write(parts)

    monkeypatch.setattr(store, "write", floor)
    with pytest.raises(ssd_kv.KVWriteError):
        ssd_kv.PrefixSpill(store, depth=0).spill(wire._Prefix((), b"", [(x, x)] * 4))
    assert store.used_pages == 0


def test_a_corrupt_layer_rolls_the_whole_spill_back(store):
    """A failed layer read discards the rest of the restore: pages freed, the
    spilled prefix refuses later reads - half a prefix is never served."""
    x = encode(np.arange(2 * 16 * 8, dtype=np.float32).reshape(2, 16, 8), F32)
    on_disk = ssd_kv.PrefixSpill(store, depth=0).spill(wire._Prefix((), b"", [(x, x)] * 3)).layers
    assert isinstance(on_disk, ssd_kv.SpilledLayers) and store.used_pages == 3
    assert _same(on_disk[0][0], x)
    bad = ssd_kv.aligned(store.page)
    bad[:] = 0xEE
    store._io(os.pwrite, bad, on_disk._records[1].pages[0] * store.page)
    with pytest.raises(ssd_kv.KVReadError, match="CRC-32"):
        on_disk[1]
    assert store.used_pages == 0 and len(on_disk) == 0
    with pytest.raises(ssd_kv.KVReadError, match="rolled back"):
        on_disk[1]


def test_a_corrupt_prefetched_layer_rolls_back_the_read_ahead(store):
    x = encode(np.arange(2 * 16 * 8, dtype=np.float32).reshape(2, 16, 8), F32)
    on_disk = ssd_kv.PrefixSpill(store, depth=2).spill(wire._Prefix((), b"", [(x, x)] * 3)).layers
    bad = ssd_kv.aligned(store.page)
    bad[:] = 0xEE
    store._io(os.pwrite, bad, on_disk._records[1].pages[0] * store.page)
    on_disk.prefetch()
    assert sorted(on_disk._ahead) == [0, 1]
    with pytest.raises(ssd_kv.KVReadError, match="CRC-32"):
        on_disk[1]
    assert on_disk._ahead == {} and store.used_pages == 0 and len(on_disk) == 0


def test_a_partial_read_raises_and_leaves_no_bytes_behind(store, monkeypatch):
    rec = store.write([b"x" * 5 * 1024])
    calls = []

    def stall(_call, _buf, offset):
        calls.append(offset)
        if len(calls) == 1:
            raise OSError(errno.EIO, f"KV page I/O stopped at byte {offset + 4096}")
        raise AssertionError("a failed read must not be retried")

    monkeypatch.setattr(store, "_io", stall)
    with pytest.raises(ssd_kv.KVReadError, match="read failed"):
        store.read(rec)
    assert store.bytes_read == 0 and store.used_pages == 1 and calls == [0]


def test_crc32_combine_matches_zlib_across_arbitrary_splits():
    rng = np.random.default_rng(7)
    data = rng.integers(0, 256, 4099, dtype=np.uint8).tobytes()
    full_crc = zlib.crc32(data)
    for split in (0, 1, 2, 7, 16, 63, 64, 65, 513, 1024, 2047, 4098, 4099):
        c1 = zlib.crc32(data[:split])
        c2 = zlib.crc32(data[split:])
        assert ssd_kv._crc32_combine(c1, c2, len(data) - split) == full_crc
    # Multi-way sequential combine across uneven window sizes.
    cuts = (0, 13, 77, 1024, 1025, 2500, len(data))
    acc = 0
    for a, b in itertools.pairwise(cuts):
        seg = data[a:b]
        w = zlib.crc32(seg)
        acc = w if a == 0 else ssd_kv._crc32_combine(acc, w, len(seg))
    assert acc == full_crc


def test_crc32_chunks_and_verify_hash_each_window_once(tmp_path, monkeypatch):
    """Single-pass GF(2) combine hashes each window once on write and once on read
    instead of hashing every byte twice."""
    monkeypatch.setattr(ssd_kv, "CRC_CHUNK", 64)
    real_crc32 = zlib.crc32
    calls = []

    def counting_crc32(buf, value=0):
        calls.append((len(buf), value))
        return real_crc32(buf, value)

    monkeypatch.setattr(ssd_kv.zlib, "crc32", counting_crc32)
    store = ssd_kv.BlockStore(str(tmp_path), 4 * ssd_kv.ALIGN)
    try:
        blob = np.arange(200, dtype=np.uint8)  # 4 windows: 64 + 64 + 64 + 8
        rec = store.write([blob.tobytes()])
        assert len(calls) == 4 and all(v == 0 for _, v in calls)
        assert rec.crc == real_crc32(blob.tobytes())
        assert list(rec.chunk_crcs) == [real_crc32(blob[at : at + 64].tobytes()) for at in range(0, 200, 64)]
        calls.clear()
        got = store.read(rec)
        assert len(calls) == 4 and all(v == 0 for _, v in calls)
        assert got.tobytes() == blob.tobytes()
    finally:
        store.close()


def test_blockstore_reuses_write_stage_and_zeros_alignment_tail(store):
    """Repeated writes reuse the page-aligned mmap stage without leaking tail bytes."""
    big = bytes([0xAB]) * (2 * store.page - 37)
    rec_big = store.write([big])
    stage_mm = store._stage_mm
    assert stage_mm is not None

    # Smaller write reuses the exact same staging mapping and zeros its I/O tail.
    small = bytes([0x33]) * 123
    rec_small = store.write([small])
    assert store._stage_mm is stage_mm
    raw_page = ssd_kv.aligned(ssd_kv.ALIGN)
    store._io(lambda fd, mv, off: os.preadv(fd, [mv], off), raw_page, rec_small.pages[0] * store.page)
    assert raw_page[:123].tobytes() == small
    assert not raw_page[123:].any(), "stale bytes from previous write leaked into page tail"
    assert store.read(rec_big).tobytes() == big
    assert store.read(rec_small).tobytes() == small

    # Larger write grows the staging buffer cleanly.
    bigger = bytes([0x55]) * (3 * store.page + 11)
    rec_bigger = store.write([bigger])
    assert store._stage_mm is not stage_mm
    assert store.read(rec_bigger).tobytes() == bigger


def test_window_crcs_hash_in_order_and_match_the_serial_pass(monkeypatch):
    """The pooled window pass gives the serial loop's CRCs in the same
    order, and a single window never reaches the pool."""
    monkeypatch.setattr(ssd_kv, "CRC_CHUNK", 64)
    blob = np.arange(200, dtype=np.uint8)
    got = ssd_kv._window_crcs(blob)
    want = [zlib.crc32(blob[at : at + 64].tobytes()) for at in range(0, 200, 64)]
    assert got == want
    # one window: no pool submission (the map path needs >= 2)
    assert ssd_kv._window_crcs(blob[:40]) == [zlib.crc32(blob[:40].tobytes())]


def test_parallel_window_crcs_still_name_the_first_bad_window(tmp_path, monkeypatch):
    """A corrupt middle window raises the same index the serial scan
    would have named."""
    monkeypatch.setattr(ssd_kv, "CRC_CHUNK", 64)
    store = ssd_kv.BlockStore(str(tmp_path), 4 * ssd_kv.ALIGN)
    try:
        blob = np.arange(200, dtype=np.uint8)
        rec = store.write([blob.tobytes()])
        page = ssd_kv.aligned(len(rec.pages) * store.page)
        page[: rec.nbytes] = blob
        page[140] ^= 1  # window 2 (bytes 128..191); window 0..1 stay clean
        for i, first, count in ssd_kv._runs(rec.pages):
            store._io(os.pwrite, page[i * store.page : (i + count) * store.page], first * store.page)
        with pytest.raises(ssd_kv.KVReadError, match="window 2 at byte 128"):
            store.read(rec)
    finally:
        store.close()
