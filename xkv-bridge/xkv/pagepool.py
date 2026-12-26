"""Zero-copy page pool: recycled buffers for per-request XKV layer arrays.

Every KV import allocates its (layer, tensor) slot arrays fresh (wire._slot)
and every prefix-cache miss copies each of them again (wire._copy_prefix, for
the snapshot the cache keeps). When the snapshot is later evicted those arrays
die, and the next request re-mmaps the same hundreds of megabytes. At
128K-240K tokens an np.empty of that size is an mmap whose pages are faulted
in on first write — once per request, per layer, per tensor.

PagePool recycles those buffers. acquire() returns a _PooledArray that owns
its memory outright; when its last reference dies — counting views, since a
slice or memoryview holds .base here — __del__ returns the buffer to its
(shape, dtype) freelist instead of freeing it. Eviction, snapshot
replacement, and ordinary garbage collection all recycle automatically; no
call site has to name the pool at release time.

The pool is zero-copy by construction: the object callers write through IS
the freelist buffer, never a copy of it. A buffer is reissued only when
nothing can still see it, and the wire layer already guarantees every slot
is fully overwritten before a layer completes (_check_tiling rejects gaps),
so bytes from a previous request can never leak into a finished layer.

max_bytes bounds what freelists retain; recycling a buffer that would take
the pool over the cap frees it normally. The pool is safe to share across
the receiver's sockets: acquire and recycling both run under one lock.
"""

import threading
import weakref

import numpy as np

POOL_MAX_BYTES = 16 << 30


class _PooledArray(np.ndarray):
    """A buffer a PagePool issued: dying returns it to the freelist.

    Constructed directly (not as a view), so it owns its memory and every
    downstream view keeps .base pointed here — the buffer is reissued only
    after the last slice, field view, or memoryview derived from it is gone.
    """

    def __new__(cls, shape, dtype, pool):
        obj = super().__new__(cls, shape, dtype)
        obj._pool_ref = weakref.ref(pool)
        obj._in_pool = False
        return obj

    def __array_finalize__(self, obj):
        # Views inherit the parent's __dict__; one is not the buffer's owner and
        # must never recycle itself while the pooled buffer lives on beneath it.
        self._pool_ref = None
        self._in_pool = False

    def __del__(self):
        try:
            ref = getattr(self, "_pool_ref", None)
            pool = ref() if ref is not None else None
            if pool is not None:
                pool._recycle(self)
        except Exception:
            pass


class PagePool:
    """Freelist allocator for XKV tensor buffers.

    acquire(shape, dtype) hands out a recycled buffer when one of that exact
    shape and dtype is free, else a fresh allocation. Either way the caller
    gets a _PooledArray whose death recycles it — it can be stored in
    EncodedTensor.data, sliced for prefix salvage, wrapped in memoryviews,
    and forgotten; the buffer comes back when nothing references it.

    release(a) returns a buffer early, for a caller that knows its lifecycle.
    Only release a buffer when nothing — no view, no memoryview — can still
    touch it; the pool cannot see outstanding readers.
    """

    def __init__(self, max_bytes: int = POOL_MAX_BYTES):
        if max_bytes < 0:
            raise ValueError("page pool budget must not be negative")
        self.max_bytes = max_bytes
        self._free: dict[tuple[tuple[int, ...], np.dtype], list[_PooledArray]] = {}
        self._bytes = 0
        self.hits = self.misses = self.releases = 0
        self._lock = threading.Lock()

    def acquire(self, shape, dtype) -> np.ndarray:
        """A writable buffer of exactly (shape, dtype): recycled if free, else fresh."""
        key = (tuple(int(s) for s in shape), np.dtype(dtype))
        with self._lock:
            free = self._free.get(key)
            if free:
                a = free.pop()
                self._bytes -= a.nbytes
                self.hits += 1
                a._in_pool = False
                return a
        self.misses += 1
        return _PooledArray(shape, dtype, self)

    def release(self, a) -> None:
        """Return a pool-issued buffer to its freelist. Anything else is refused."""
        ref = getattr(a, "_pool_ref", None)
        if not isinstance(a, _PooledArray) or ref is None or ref() is not self:
            raise ValueError("not a buffer this pool issued")
        self._recycle(a)

    def _recycle(self, a) -> None:
        with self._lock:
            if getattr(a, "_in_pool", False):
                return  # an explicit release raced or doubled the automatic one
            if self._bytes + a.nbytes <= self.max_bytes:
                a._in_pool = True
                self._free.setdefault((tuple(a.shape), a.dtype), []).append(a)
                self._bytes += a.nbytes
                self.releases += 1

    @property
    def retained_bytes(self) -> int:
        """Bytes the freelists currently hold for reuse."""
        with self._lock:
            return self._bytes

    @property
    def retained(self) -> int:
        """Buffers the freelists currently hold for reuse."""
        with self._lock:
            return sum(len(v) for v in self._free.values())
