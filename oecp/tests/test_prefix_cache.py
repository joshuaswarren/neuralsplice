import hashlib
import os
import struct
import subprocess
import sys
import tracemalloc
import zlib
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import pytest

from oecp.fingerprint import compute_vocab_fingerprint
from oecp.prefix_cache import PrefixCache

pytestmark = pytest.mark.skipif(os.name != "posix", reason="requires directory flock")

DESC = {
    "oecp_state_version": 1,
    "model_id": "test-weights-v1",
    "vocab_fingerprint": compute_vocab_fingerprint(10, [2], [1, 3]),
    "prefix_hash": "sha256:" + "ab" * 32,
    "pos0": 0,
    "rope": {"style": "split_half", "theta": 10000},
    "default_kv_format": {"encoding": "f16"},
    "layers": [{"layer": 0, "kind": "kv_attn"}],
}
KEY = (DESC, "q4", [1, 2, 3])


def test_restart_and_lazy_load(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"""
from oecp.prefix_cache import PrefixCache
cache = PrefixCache({str(tmp_path)!r}, max_bytes=2**22)
assert cache.put(*{KEY!r}, bytes(range(256)) * 8192)
""",
        ],
        cwd=Path(__file__).parents[1],
        check=True,
    )
    payload = bytes(range(256)) * 8192
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        cache = PrefixCache(tmp_path, max_bytes=2**22)
        assert tracemalloc.get_traced_memory()[1] - before < 256 * 1024
        assert cache.get(*KEY) == payload
        assert tracemalloc.get_traced_memory()[0] - before < 256 * 1024
        tracemalloc.reset_peak()
        assert cache.put(*KEY, payload)
        assert tracemalloc.get_traced_memory()[1] - before < 256 * 1024
    finally:
        tracemalloc.stop()


def test_v1_layout_and_exact_byte_limit(tmp_path):
    header = struct.Struct("<8sI32s32sQI")
    payload = b"\0\xff"
    size = header.size + len(payload)
    cache = PrefixCache(tmp_path, max_bytes=size)
    with patch("shutil.disk_usage") as usage:
        usage.return_value.free = (2 << 30) + size
        assert cache.put(*KEY, payload)
    (path,) = tmp_path.glob("*.kv")
    data = path.read_bytes()
    magic, version, state, tokens, length, crc = header.unpack_from(data)
    assert (magic, version) == (b"OECPKV01", 1)
    assert state != bytes(32)
    assert tokens == hashlib.sha256(struct.pack("<3I", *KEY[2])).digest()
    assert (length, crc, data[header.size :]) == (2, zlib.crc32(payload), payload)
    assert cache.get(*KEY) == payload
    assert cache.get(DESC, "q4", bytes(KEY[2])) == payload
    assert not cache.put(*KEY, payload + b"!")
    assert cache.put(*KEY, b"")
    assert cache.get(*KEY) == b""


@pytest.mark.skipif(sys.byteorder != "little" or array("I").itemsize != 4, reason="requires native little-endian u32")
@pytest.mark.parametrize("container", [list, tuple])
def test_long_lookup_uses_one_packed_token_buffer(tmp_path, container):
    cache = PrefixCache(tmp_path, max_bytes=4096)
    prefix = range(2**32 - 65536, 2**32)
    assert cache.put(DESC, "q4", prefix, b"snapshot")
    ids = container(prefix)
    tracemalloc.start()
    try:
        assert cache.get(DESC, "q4", ids) == b"snapshot"
        # Allow packed u32s and lookup overhead, but not a second full-size buffer.
        assert tracemalloc.get_traced_memory()[1] < 2 * 4 * len(ids)
    finally:
        tracemalloc.stop()


def test_invalid_inputs(tmp_path):
    assert not PrefixCache(tmp_path / "nested" / "store", max_bytes=1).put(*KEY, b"")
    for limit in (0, -1, float("inf")):
        with pytest.raises(ValueError):
            PrefixCache(tmp_path, max_bytes=limit)
    cache = PrefixCache(tmp_path, max_bytes=1024)
    with pytest.raises(ValueError):
        cache.put(DESC, "", [1], b"test")
    with pytest.raises(ValueError):
        cache.put(DESC | {"rope": {"theta": float("nan")}}, "q4", [1], b"test")
    with pytest.raises(TypeError):
        cache.put(*KEY, memoryview(bytes(1024)).cast("I"))
    for invalid in (-1, 2**32, 1.5):
        with pytest.raises(struct.error):
            cache.put(DESC, "q4", [invalid], b"test")
    assert not list(tmp_path.glob("*.kv"))


def test_identity_and_exact_tokens(tmp_path):
    cache = PrefixCache(tmp_path, max_bytes=4096)
    assert cache.get(*KEY) is None
    assert cache.put(*KEY, b"snapshot")
    for field, value in {
        "model_id": "other",
        "vocab_fingerprint": "0x01",
        "prefix_hash": "sha256:other",
        "pos0": 1,
        "rope": {},
        "default_kv_format": {},
        "layers": [],
    }.items():
        assert cache.get(DESC | {field: value}, "q4", KEY[2]) is None
    assert cache.get(DESC, "q8", KEY[2]) is None
    assert cache.get(DESC, "q4", [1, 3, 2]) is None
    assert cache.get(DESC, "q4", [1, 2]) is None
    tail = DESC | {"n_tokens": 8, "tail_offset_tokens": 3, "rope": dict(reversed(DESC["rope"].items()))}
    assert cache.get(tail, "q4", KEY[2]) == b"snapshot"


@pytest.mark.parametrize("damage", ["magic", "version", "payload", "short_header", "truncated", "extra", "oversize"])
def test_corruption_is_a_miss(tmp_path, damage):
    cache = PrefixCache(tmp_path, max_bytes=4096)
    assert cache.put(*KEY, b"original")
    (path,) = tmp_path.glob("*.kv")
    data = bytearray(path.read_bytes())
    if damage == "short_header":
        data = data[:5]
    elif damage == "truncated":
        data.pop()
    elif damage == "extra":
        data.extend(b"!")
    elif damage == "oversize":
        data.extend(bytes(4096))
    else:
        data[{"magic": 0, "version": 8, "payload": -1}[damage]] ^= 1
    path.write_bytes(data)
    assert cache.get(*KEY) is None
    assert not path.exists()
    assert cache.put(*KEY, b"repaired")
    assert cache.get(*KEY) == b"repaired"


@pytest.mark.parametrize("other", [(DESC, "q8", KEY[2]), (DESC, "q4", [3, 2, 1])])
def test_valid_record_under_wrong_key_is_not_reused(tmp_path, other):
    cache = PrefixCache(tmp_path, max_bytes=4096)
    assert cache.put(*KEY, b"expected")
    (path,) = tmp_path.glob("*.kv")
    assert cache.put(*other, b"wrong")
    (source,) = set(tmp_path.glob("*.kv")) - {path}
    path.write_bytes(source.read_bytes())
    assert cache.get(*KEY) is None
    assert cache.get(*other) == b"wrong"


def test_byte_lru_survives_restart_and_budget_shrink(tmp_path):
    cache = PrefixCache(tmp_path, max_bytes=4096)
    payload = b"a" * 128
    assert cache.put(DESC, "q4", [1], payload)
    (first,) = tmp_path.glob("*.kv")
    size = first.stat().st_size
    assert size > len(payload)
    cache = PrefixCache(tmp_path, max_bytes=2 * size)
    assert cache.put(DESC, "q4", [2], payload)
    # Advance the clock between a read hit and two new writes, without sleeping.
    tick = first.stat().st_mtime_ns + 10**12
    with patch("time.time_ns", side_effect=[tick, tick + 10**9, tick + 2 * 10**9]):
        assert cache.get(DESC, "q4", [1]) == payload
        cache = PrefixCache(tmp_path, max_bytes=2 * size)
        assert cache.put(DESC, "q4", [3], payload)
        assert cache.get(DESC, "q4", [2]) is None
        assert first.exists()  # One eviction freed exactly enough space.
        assert cache.put(DESC, "q4", [4], payload)
    assert cache.get(DESC, "q4", [1]) is None
    assert cache.get(DESC, "q4", [3]) == payload
    assert cache.get(DESC, "q4", [4]) == payload
    assert sum(p.stat().st_size for p in tmp_path.iterdir()) == 2 * size
    assert cache.put(DESC, "q4", [5], payload * 2)
    assert len(list(tmp_path.iterdir())) == 1
    PrefixCache(tmp_path, max_bytes=size)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("size", [0, 65536, 2 * 65536 + 1])
def test_identical_put_refreshes_lru_without_replacing_file(tmp_path, size):
    payload = b"a" * size
    cache = PrefixCache(tmp_path, max_bytes=1 << 20)
    tick = 1_700_000_000_000_000_000
    with patch("time.time_ns", side_effect=[tick + i * 10**9 for i in range(4)]):
        assert cache.put(*KEY, payload)
        (first,) = tmp_path.glob("*.kv")
        original = first.stat()
        cache = PrefixCache(tmp_path, max_bytes=2 * original.st_size)
        assert cache.put(DESC, "q4", [4], payload)
        assert cache.put(*KEY, payload)
        assert os.path.samestat(original, first.stat())
        assert cache.put(DESC, "q4", [5], payload)
    assert cache.get(DESC, "q4", [4]) is None
    assert cache.get(*KEY) == payload
    assert cache.get(DESC, "q4", [5]) == payload


@pytest.mark.parametrize("damage", ["header", "last_byte", "truncated", "extra"])
def test_put_repairs_damaged_record_before_reuse(tmp_path, damage):
    cache = PrefixCache(tmp_path, max_bytes=1 << 20)
    payload = bytes(range(256)) * 512 + b"!"
    assert cache.put(*KEY, payload)
    (path,) = tmp_path.glob("*.kv")
    data = bytearray(path.read_bytes())
    if damage == "truncated":
        data.pop()
    elif damage == "extra":
        data.extend(b"!")
    else:
        # A damaged last byte leaves the original length and CRC in the header.
        data[0 if damage == "header" else -1] ^= 1
    path.write_bytes(data)
    assert cache.put(*KEY, payload)
    assert cache.get(*KEY) == payload


def test_refusal_and_failed_replace_preserve_old_record(tmp_path):
    cache = PrefixCache(tmp_path, max_bytes=512)
    assert cache.put(*KEY, b"old")
    assert not cache.put(*KEY, bytes(512))
    with patch("shutil.disk_usage") as usage:
        usage.return_value.free = 2 << 30
        assert not cache.put(*KEY, b"new")
        assert not cache.put(*KEY, b"old")
    for operation in ("os.fsync", "os.replace"):
        with patch(operation, side_effect=OSError("interrupted")), pytest.raises(OSError, match="interrupted"):
            cache.put(*KEY, b"new")
        assert len(list(tmp_path.iterdir())) == 1
        assert cache.get(*KEY) == b"old"
    assert cache.put(*KEY, b"new")
    assert cache.get(*KEY) == b"new"


def test_warm_readers_verify_the_same_snapshot_concurrently(tmp_path, monkeypatch):
    stores = [PrefixCache(tmp_path, max_bytes=1 << 20) for _ in range(8)]
    payload = bytes(range(256)) * 256
    assert stores[0].put(*KEY, payload)
    readers = Barrier(len(stores), timeout=5)
    crc32 = zlib.crc32

    def verify(data):
        readers.wait()
        return crc32(data)

    monkeypatch.setattr(zlib, "crc32", verify)
    with ThreadPoolExecutor(max_workers=len(stores)) as workers:
        assert list(workers.map(lambda store: store.get(*KEY), stores)) == [payload] * len(stores)


@pytest.mark.parametrize("corrupt", [False, True])
def test_inflight_read_cannot_touch_or_unlink_a_replacement(tmp_path, monkeypatch, corrupt):
    cache = PrefixCache(tmp_path, max_bytes=4096)
    assert cache.put(*KEY, b"old")
    (path,) = tmp_path.glob("*.kv")
    if corrupt:
        path.write_bytes(path.read_bytes()[:-1] + b"!")
    crc32 = zlib.crc32

    def replace_during_verify(data):
        monkeypatch.setattr(zlib, "crc32", crc32)
        workers.submit(cache.put, *KEY, b"new").result(timeout=5)
        os.utime(path, (1, 1))
        return crc32(data)

    monkeypatch.setattr(zlib, "crc32", replace_during_verify)
    with ThreadPoolExecutor(max_workers=1) as workers:
        assert cache.get(*KEY) == (None if corrupt else b"old")
    assert path.stat().st_mtime == 1
    assert cache.get(*KEY) == b"new"


def test_separate_writers_share_one_budget(tmp_path):
    payload = bytes(512)
    stores = [PrefixCache(tmp_path, max_bytes=1024) for _ in range(4)]

    def publish(i):
        return stores[i].put(DESC, "q4", [i], payload)

    with ThreadPoolExecutor(max_workers=4) as workers:
        assert all(workers.map(publish, range(4)))
    assert len(list(tmp_path.iterdir())) == 1
    hits = [store.get(DESC, "q4", [i]) for i, store in enumerate(stores)]
    assert hits.count(payload) == 1


def test_symlink_is_not_a_snapshot(tmp_path):
    cache = PrefixCache(tmp_path, max_bytes=512)
    assert cache.put(*KEY, b"data")
    (path,) = tmp_path.glob("*.kv")
    other = path.rename(tmp_path / "other")
    path.symlink_to(other)
    assert cache.get(*KEY) is None
    assert other.exists()
    assert cache.put(*KEY, b"data")
    assert not path.is_symlink()
    assert cache.get(*KEY) == b"data"
    assert other.exists()


def test_recovery_removes_only_cache_temps(tmp_path):
    (tmp_path / ".oecp-abcd.tmp").write_bytes(b"partial")
    other = tmp_path / "oecp-unrelated.kv"
    other.write_bytes(bytes(1024))
    PrefixCache(tmp_path, max_bytes=512)
    assert list(tmp_path.iterdir()) == [other]
