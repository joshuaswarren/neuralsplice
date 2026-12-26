"""Zero-copy page pool: recycled buffers for per-request XKV layer arrays.

Every KV import allocates its (layer, tensor) slot arrays fresh (wire._slot)
and every prefix-cache miss copies each of them again (wire._copy_prefix, for
the snapshot the cache keeps). When the snapshot is later evicted those arrays
die, and the next request re-mmaps the same hundreds of megabytes. At
128K-240K tokens an np.empty of that size is an mmap whose pages are faulted
in on first write — once per request, per layer, per tensor.

PagePool recycles those buffers. acquire() wraps a raw allocation without
copying it; when the last reference to the wrapper dies (including views),
a finalizer returns the raw allocation to its (shape, dtype) freelist.
Eviction and snapshot replacement recycle automatically; no call site has
to name the pool at release time.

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


class _PageStorage(np.ndarray):
    """Owns the bytes. Use a distinct type so NumPy does not collapse a plain
    ndarray view's base chain past the issued wrapper to the raw buffer.
    """


class _PooledArray(np.ndarray):
    """One lease on a raw allocation; a fresh wrapper for each issue."""

    def __new__(cls, shape, dtype, pool, *, buffer):
        obj = super().__new__(cls, shape, dtype, buffer=buffer)
        obj._pool_ref = weakref.ref(pool)
        obj._lease = object()  # independent of Python wrapper address reuse
        return obj

    def __array_finalize__(self, obj):
        # Views hold the issued wrapper alive but do not own its lease.
        self._pool_ref = None
        self._lease = None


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
        self._free: dict[tuple[tuple[int, ...], np.dtype], list[_PageStorage]] = {}
        self._bytes = 0
        self.hits = self.misses = self.releases = 0
        self._lock = threading.Lock()
        self._finalizers: dict[object, weakref.finalize] = {}

    def acquire(self, shape, dtype) -> np.ndarray:
        """A writable buffer of exactly (shape, dtype): recycled if free, else fresh."""
        key = (tuple(int(s) for s in shape), np.dtype(dtype))
        raw = None
        with self._lock:
            free = self._free.get(key)
            if free:
                raw = free.pop()
                self._bytes -= raw.nbytes
                self.hits += 1
            else:
                self.misses += 1
        if raw is None:
            raw = np.ndarray.__new__(_PageStorage, *key)
        return self._issue(raw)

    def _issue(self, raw: _PageStorage) -> np.ndarray:
        """A fresh wrapper around `raw`; its true death returns the raw buffer."""
        wrapper = _PooledArray(raw.shape, raw.dtype, self, buffer=raw)
        lease = wrapper._lease
        finalize = weakref.finalize(wrapper, self._recycle_ref, lease, raw)
        with self._lock:
            self._finalizers[lease] = finalize
        return wrapper

    def release(self, a) -> None:
        """Return a pool-issued buffer to its freelist. Anything else is refused;
        a second release of the same buffer is a no-op."""
        if not isinstance(a, _PooledArray) or a._pool_ref is None or a._pool_ref() is not self:
            raise ValueError("not a buffer this pool issued")
        with self._lock:
            finalize = self._finalizers.get(a._lease)
        if finalize is not None:
            finalize()  # one-shot; recycles outside the lookup lock

    def _recycle_ref(self, lease: object, raw: _PageStorage) -> None:
        key = (raw.shape, raw.dtype)
        free: list[_PageStorage] = []
        with self._lock:
            del self._finalizers[lease]
            if self._bytes + raw.nbytes <= self.max_bytes:
                self._free.setdefault(key, free).append(raw)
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
