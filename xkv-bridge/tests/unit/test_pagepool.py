"""The page pool's recycling contract, and its wire.Reader integration."""

import gc
from dataclasses import replace

import numpy as np
import pytest

from xkv import pagepool, wire
from xkv.tensor import F16, Q8_0, encode

H, S, D, L = 2, 24, 64, 3


def _desc(fmt: wire.TensorFormat) -> wire.Descriptor:
    return wire.Descriptor("test", L, H, D, D, "split_half", 1e4, S, 0, fmt, fmt, next_token=42)


def _stream(fmt, make):
    frames: list[bytes] = []
    w = wire.Writer(wire.collect(frames), _desc(fmt))
    w.tokens(np.arange(S))
    for layer, (k, v) in enumerate(make()):
        w.layer(layer, k, v, 8)
    w.end()
    return b"".join(frames)


def _layers(enc):
    rng = np.random.default_rng(7)
    return [(encode(rng.standard_normal((H, S, D)), enc),
             encode(rng.standard_normal((H, S, D)), enc)) for _ in range(L)]


def test_acquire_returns_a_writable_array_of_the_asked_shape_and_dtype():
    a = pagepool.PagePool().acquire((3, 5), "<f2")
    assert a.shape == (3, 5) and a.dtype == np.dtype("<f2")
    a[:] = 1.5
    assert a[0, 0] == 1.5


def test_a_dead_buffer_is_reissued_for_the_same_shape_and_dtype():
    pool = pagepool.PagePool()
    a = pool.acquire((4, 4), np.uint8)
    del a
    b = pool.acquire((4, 4), np.uint8)
    assert b.shape == (4, 4)
    assert pool.hits == 1 and pool.releases == 1 and pool.retained == 0


def test_acquire_and_reissue_share_the_raw_allocation():
    pool = pagepool.PagePool()
    a = pool.acquire((3, 5), np.float32)
    raw = a.base
    address = a.__array_interface__["data"][0]
    assert address == raw.__array_interface__["data"][0]
    a.fill(17)
    np.testing.assert_array_equal(raw, np.full((3, 5), 17, dtype=np.float32))
    del a

    b = pool.acquire((3, 5), np.float32)
    assert pool.hits == 1
    assert b.base is raw
    assert b.__array_interface__["data"][0] == address


def test_the_pool_survives_three_cycles_without_degrading():
    """Recycling must not rely on ``__del__``: handing the dying object back
    resurrects it and CPython never runs ``__del__`` again, so a pool built
    that way reissues at half rate (hits plateau at 1). Finalize-on-wrapper
    recycles every cycle: hits keep climbing across acquires."""
    pool = pagepool.PagePool()
    for _ in range(2):
        buf = pool.acquire((4, 4), np.uint8)
        del buf
        gc.collect()
        again = pool.acquire((4, 4), np.uint8)
        del again
        gc.collect()
    # Four issues after one miss: every death recycled, no half-rate decay.
    assert pool.hits == 3 and pool.misses == 1 and pool.retained == 1


def test_shape_and_dtype_keep_buffers_on_separate_freelists():
    pool = pagepool.PagePool()
    a, b = pool.acquire((4, 4), np.uint8), pool.acquire((2, 8), np.uint8)
    del a, b
    assert pool.retained == 2
    c = pool.acquire((2, 8), np.uint8)
    assert c.shape == (2, 8) and pool.hits == 1
    assert pool.acquire((4, 4), np.uint8).shape == (4, 4)


def test_a_live_view_keeps_its_buffer_out_of_the_pool():
    pool = pagepool.PagePool()
    a = pool.acquire((4, 4), np.uint8)
    v = a[:2]  # a prefix-salvage slice: the buffer must not be reissued under it
    del a
    assert pool.retained == 0
    del v
    assert pool.retained == 1


@pytest.mark.parametrize("plain_view", [np.asarray, lambda a: a.view(np.ndarray)])
def test_a_base_ndarray_view_keeps_the_lease(plain_view):
    pool = pagepool.PagePool()
    a = pool.acquire((4,), np.uint8)
    a.fill(23)
    view = plain_view(a)
    assert type(view) is np.ndarray and np.shares_memory(view, a)
    address = a.__array_interface__["data"][0]
    del a
    gc.collect()

    assert pool.retained == 0
    b = pool.acquire((4,), np.uint8)
    assert b.__array_interface__["data"][0] != address
    b.fill(99)
    np.testing.assert_array_equal(view, [23, 23, 23, 23])

    del view
    gc.collect()
    assert pool.retained == 1


def test_a_view_never_recycles_itself():
    # A view has no lease of its own and cannot return the buffer early.
    pool = pagepool.PagePool()
    a = pool.acquire((4, 4), np.uint8)
    v1, v2, v3 = a[:2], a[0], a.reshape(-1)[1:3]
    del v1, v2, v3
    assert pool.retained == 0 and pool.releases == 0


def test_a_memoryview_counts_as_a_reference():
    pool = pagepool.PagePool()
    a = pool.acquire((4,), np.uint8)
    mv = memoryview(a)
    del a
    assert pool.retained == 0
    mv.release()
    assert pool.retained == 1


def test_release_returns_a_buffer_early_and_a_second_release_is_a_noop():
    pool = pagepool.PagePool()
    a = pool.acquire((4, 4), np.uint8)
    pool.release(a)
    pool.release(a)
    assert pool.retained == 1 and pool.releases == 1


def test_release_and_gc_remove_leases_without_recycling_a_new_issue():
    pool = pagepool.PagePool()
    for _ in range(16):
        early = pool.acquire((4,), np.uint8)
        assert len(pool._finalizers) == 1
        pool.release(early)
        assert not pool._finalizers

        current = pool.acquire((4,), np.uint8)
        assert current.base is early.base
        released = pool.releases
        pool.release(early)  # the old wrapper cannot release the new lease
        del early
        gc.collect()
        assert pool.releases == released
        assert len(pool._finalizers) == 1 and pool.retained == 0

        del current
        gc.collect()
        assert not pool._finalizers
        assert pool.retained == 1 and pool.releases == released + 1


def test_release_refuses_anything_the_pool_did_not_issue():
    pool, other = pagepool.PagePool(), pagepool.PagePool()
    for bad in (np.zeros(4), other.acquire((4,), np.uint8), pool.acquire((4,), np.uint8)[:2]):
        with pytest.raises(ValueError, match="pool"):
            pool.release(bad)


def test_over_budget_buffers_are_freed_not_retained():
    pool = pagepool.PagePool(max_bytes=8)
    a = pool.acquire((4, 4), np.uint8)
    del a
    assert pool.retained == 0 and pool.releases == 0
    assert not pool._finalizers
    assert pool.acquire((4, 4), np.uint8) is not None and pool.misses == 2


def _assert_same_tensors(ref, seq):
    for rk, pk, rv, pv in zip(ref.k, seq.k, ref.v, seq.v, strict=True):
        for name in rk.data:
            np.testing.assert_array_equal(pk.data[name], rk.data[name])
            np.testing.assert_array_equal(pv.data[name], rv.data[name])


@pytest.mark.parametrize("fmt,make", [
    (wire.TensorFormat(F16), lambda: _layers(F16)),
    (wire.TensorFormat(Q8_0), lambda: _layers(Q8_0)),
])
def test_pooled_read_returns_identical_tensors_and_recycles_them(fmt, make):
    buf = _stream(fmt, make)
    ref = wire.read(buf)
    pool = pagepool.PagePool()
    seq = wire.read(buf, pool=pool)
    assert pool.hits == 0 and pool.misses == 2 * L
    # The comparison's loop variables would keep the last K,V tensors alive past
    # `del seq`, so it runs in a helper whose locals die on return.
    _assert_same_tensors(ref, seq)
    del seq
    assert pool.retained == 2 * L  # every K,V buffer back in the pool
    seq = wire.read(buf, pool=pool)
    assert pool.hits == 2 * L and pool.misses == 2 * L  # all reissued, none allocated
    _assert_same_tensors(ref, seq)


def test_cached_prefix_copies_recycle_into_the_pool():
    pool = pagepool.PagePool()
    cache: dict = {}
    fmt = wire.TensorFormat(F16)
    d = replace(_desc(fmt), prefix_hash="abc123", tail_offset_tokens=8)
    frames: list[bytes] = []
    w = wire.Writer(wire.collect(frames), d)
    w.tokens(np.arange(S))
    for layer, (k, v) in enumerate(_layers(F16)):
        w.layer(layer, k, v, 8)
    w.end()
    seq = wire.read(b"".join(frames), prefix_cache=cache, pool=pool)
    assert len(cache) == 1
    del seq
    n_slots = pool.retained
    assert n_slots == 2 * L
    cache.clear()  # evict the snapshot: its copies die into the pool as well
    assert pool.retained == 4 * L
