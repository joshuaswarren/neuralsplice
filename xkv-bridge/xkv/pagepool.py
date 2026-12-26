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
    """A buffer a PagePool issued.

    Constructed directly (not as a view), so it owns its memory and every
    downstream view keeps .base pointed here. Recycling is driven by
    ``weakref.finalize`` on the wrapper, not ``__del__``: appending the dying
    object to a freelist resurrects it, and CPython runs ``__del__`` at most
    once — the second death would never recycle. The pool holds the *raw*
    buffer and hands out a fresh wrapper per issue, so every issue's death
    returns the buffer exactly once.
    """

    def __new__(cls, shape, dtype, pool):
        obj = super().__new__(cls, shape, dtype)
        obj._pool = pool
        return obj

    def __array_finalize__(self, obj):
        # Views inherit the parent's __dict__; one is not the buffer's owner and
        # must never recycle itself while the pooled buffer lives on beneath it.
        self._pool = None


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
        self._finalizers = {}

    def acquire(self, shape, dtype) -> np.ndarray:
        """A writable buffer of exactly (shape, dtype): recycled if free, else fresh."""
        key = (tuple(int(s) for s in shape), np.dtype(dtype))
        with self._lock:
            free = self._free.get(key)
            if free:
                raw = free.pop()
                self._bytes -= raw.nbytes
                self.hits += 1
            else:
                raw = np.empty(shape, dtype)
                self.misses += 1
        return self._issue(raw)

    def _issue(self, raw) -> np.ndarray:
        """A fresh wrapper around `raw`; its true death returns the raw buffer."""
        wrapper = _PooledArray.__new__(_PooledArray, raw.shape, raw.dtype, self)
        wrapper[...] = raw
        finalize = weakref.finalize(wrapper, self._recycle_ref, raw)
        # Holding the finalize on the pool (not the wrapper) keeps the callback
        # callable even if the pool itself dies after the wrapper.
        self._finalizers.setdefault(id(wrapper), finalize)
        return wrapper

    def release(self, a) -> None:
        """Return a pool-issued buffer to its freelist. Anything else is refused;
        a second release of the same buffer is a no-op."""
        if not isinstance(a, _PooledArray):
            raise ValueError("not a buffer this pool issued")
        if getattr(a, "_pool", None) is not self:
            if id(a) not in self._finalizers:
                raise ValueError("not a buffer this pool issued")
            return  # already returned early; a second release is a no-op
        finalize = self._finalizers.get(id(a))
        if finalize is None:
            raise ValueError("not a buffer this pool issued")
        finalize()
        a._pool = None

    def _recycle_ref(self, raw) -> None:
        with self._lock:
            if self._bytes + raw.nbytes <= self.max_bytes:
                key = (tuple(raw.shape), raw.dtype)
                self._free.setdefault(key, []).append(raw)
                self._bytes += raw.nbytes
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
