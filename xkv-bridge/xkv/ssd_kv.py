"""An NVMe tier for the decode node's resident KV prefix.

The store keeps KV bytes in fixed, 4 KiB-aligned pages of one unlinked file,
opened with O_DIRECT where the filesystem takes it. Writes and reads go
through page-aligned host buffers, so the kernel can move them without the
page cache. Contiguous pages move in one positional call. I/O stops at the
next 4 KiB boundary after the payload instead of padding the whole last page.
A record keeps a CRC-32 over its bytes and one per 16 MiB window to pinpoint
corruption. A read whose bytes differ raises. A write refuses when it would
leave the store's filesystem below a
2 GiB free-disk floor, and a failed layer read rolls the whole spilled restore
back: read-ahead drained, pages freed, later reads refused.

`spill` turns a resident prefix (`wire._Prefix`) into one whose layers stay
on disk. The wire reader starts `prefetch()` when a prefix hit's descriptor
arrives, so the prefix streams off the disk while the tail streams off the
network. Each layer it restores comes back byte for byte.

The page layout, aligned staging, run coalescing and bounded read-ahead
follow PocketKV's SSD tier (github.com/karankulshrestha/pocketkv, Apache-2.0).
PocketKV also drops KV blocks with a Quest top-k selection, which can change
the output against dense attention; this tier drops nothing.
"""

from __future__ import annotations

import errno
import heapq
import mmap
import os
import secrets
import threading
import zlib
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np

from .tensor import EncodedTensor
from .wire import _Prefix

ALIGN = 4096
PAGE = 1 << 20
_PAD = 64  # every array starts on a 64-byte boundary inside a record
CRC_CHUNK = 16 << 20  # CRC-32 windows: verification folds a large record 16 MiB at a time
FREE_DISK_FLOOR = 2 << 30  # refuse a write that would leave less than 2 GiB free on the filesystem


def aligned(nbytes: int) -> np.ndarray:
    """nbytes zeroed bytes on a page boundary (an anonymous mapping)."""
    return np.frombuffer(mmap.mmap(-1, max(nbytes, 1)), np.uint8, nbytes)


def _io_bytes(nbytes: int) -> int:
    return nbytes + (-nbytes % ALIGN)


def _runs(pages: Sequence[int]):
    """(index into pages, first page, count) for each run of consecutive page ids."""
    i = 0
    while i < len(pages):
        j = i + 1
        while j < len(pages) and pages[j] == pages[j - 1] + 1:
            j += 1
        yield i, pages[i], j - i
        i = j


class KVReadError(OSError):
    """A stored record could not be read back as it was written."""


class KVWriteError(OSError):
    """A record was refused before writing (the free-disk floor)."""


@dataclass(frozen=True)
class Record:
    pages: tuple[int, ...]
    nbytes: int
    crc: int
    chunk_crcs: tuple[int, ...] = ()  # CRC-32 of each CRC_CHUNK window, so a bad window is named


def _gf2_matrix_times(mat: tuple[int, ...], vec: int) -> int:
    s = 0
    i = 0
    while vec:
        if vec & 1:
            s ^= mat[i]
        vec >>= 1
        i += 1
    return s


def _gf2_matrix_square(mat: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(_gf2_matrix_times(mat, row) for row in mat)


def _build_crc32_byte_mats(bits: int = 48) -> tuple[tuple[int, ...], ...]:
    """Precompute GF(2) zero-extension matrices for 2**k zero bytes (IEEE 802.3 CRC-32)."""
    odd0 = (0xEDB88320, *(1 << (n - 1) for n in range(1, 32)))  # 1 zero bit
    mat = _gf2_matrix_square(_gf2_matrix_square(_gf2_matrix_square(odd0)))  # 8 zero bits = 1 byte
    mats = [mat]
    for _ in range(1, bits):
        mat = _gf2_matrix_square(mat)
        mats.append(mat)
    return tuple(mats)


_CRC32_BYTE_MATS = _build_crc32_byte_mats()


def _crc32_combine(crc1: int, crc2: int, len2: int) -> int:
    """Exact GF(2) CRC-32 combination: crc32(A || B) from crc32(A), crc32(B), len(B)."""
    if len2 <= 0:
        return crc1 & 0xFFFFFFFF
    c = crc1 & 0xFFFFFFFF
    n = len2
    bit = 0
    while n:
        if n & 1:
            c = _gf2_matrix_times(_CRC32_BYTE_MATS[bit], c)
        n >>= 1
        bit += 1
    return (c ^ (crc2 & 0xFFFFFFFF)) & 0xFFFFFFFF


# zlib.crc32 releases the GIL, so the 16 MiB windows of one record can
# verify/chunk in parallel. A small dedicated pool: the read-ahead pool
# must never run these (a layer read waiting on its own CRC futures
# inside the same bounded pool would deadlock).
_CRC_POOL_SIZE = 4
_crc_pool: ThreadPoolExecutor | None = None
_crc_pool_lock = threading.Lock()


def _window_crcs(data: np.ndarray) -> list[int]:
    """One CRC-32 per CRC_CHUNK window of `data`, in order. A single
    window needs no pool; two or more run on the shared CRC threads."""
    windows = [data[at : at + CRC_CHUNK] for at in range(0, len(data), CRC_CHUNK)]
    if len(windows) < 2:
        return [zlib.crc32(w) for w in windows]
    global _crc_pool
    with _crc_pool_lock:
        if _crc_pool is None:
            _crc_pool = ThreadPoolExecutor(_CRC_POOL_SIZE, thread_name_prefix="xkv-ssd-crc")
        pool = _crc_pool
    return list(pool.map(zlib.crc32, windows))


def _crc32_chunks(data: np.ndarray) -> tuple[int, tuple[int, ...]]:
    """Whole-record CRC-32 and each CRC_CHUNK (16 MiB) window's own, in a single pass."""
    windows = _window_crcs(data)
    crc = 0
    for i, w_crc in enumerate(windows):
        win_len = min(CRC_CHUNK, len(data) - i * CRC_CHUNK)
        crc = w_crc if i == 0 else _crc32_combine(crc, w_crc, win_len)
    return crc, tuple(windows)


def _verify_crc(data: np.ndarray, rec: Record) -> None:
    """Verify the record in CRC_CHUNK (16 MiB) windows in a single pass; a differing window is named."""
    window_crcs = _window_crcs(data)
    crc, expected = 0, rec.chunk_crcs
    for i, w_crc in enumerate(window_crcs):
        if i < len(expected) and w_crc != expected[i]:
            raise KVReadError(errno.EIO, f"NVMe KV record failed its CRC-32 in window {i} at byte {i * CRC_CHUNK}")
        win_len = min(CRC_CHUNK, len(data) - i * CRC_CHUNK)
        crc = w_crc if i == 0 else _crc32_combine(crc, w_crc, win_len)
    if crc != rec.crc:
        raise KVReadError(errno.EIO, "NVMe KV record failed its CRC-32")


def _free_disk_bytes(directory: str) -> int:
    st = os.statvfs(directory)
    return st.f_bavail * st.f_frsize


class BlockStore:
    """Paged KV bytes in one file under `directory`, removed from the directory at open.

    The file has no name once open, so it goes away with the descriptor and no
    prompt-derived bytes outlive the process. `direct` reports whether the
    open took O_DIRECT. One thread allocates and frees; reads may run on others.
    """

    def __init__(self, directory: str, page_bytes: int = PAGE, *, direct: bool = True,
                 free_disk_floor: int = FREE_DISK_FLOOR):
        if page_bytes <= 0 or page_bytes % ALIGN:
            raise ValueError(f"page_bytes must be a positive multiple of {ALIGN}")
        if free_disk_floor < 0:
            raise ValueError("free_disk_floor must be nonnegative")
        self.directory, self.free_floor = directory, free_disk_floor
        flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
        path = os.path.join(directory, f".xkv-kv-{os.getpid()}-{secrets.token_hex(8)}")
        self.direct = direct and hasattr(os, "O_DIRECT")
        try:
            fd = os.open(path, flags | (os.O_DIRECT if self.direct else 0), 0o600)
        except OSError as e:
            if not self.direct or e.errno != errno.EINVAL:
                raise
            self.direct = False  # the filesystem refuses O_DIRECT (EINVAL at open)
            fd = os.open(path, flags, 0o600)
        os.remove(path)
        self.fd, self.page = fd, page_bytes
        self._free: list[int] = []
        self.file_pages = 0
        self.bytes_written = self.bytes_read = 0
        self._count = threading.Lock()  # read-ahead threads add to bytes_read
        self._stage_lock = threading.Lock()
        self._stage_mm: mmap.mmap | None = None
        self._stage_buf: np.ndarray | None = None

    def _write_stage(self, nbytes: int) -> np.ndarray:
        """Reusable page-aligned write staging buffer; avoids per-layer mmap/page-fault storms."""
        if nbytes == 0:
            return np.empty(0, dtype=np.uint8)
        if self._stage_buf is None or len(self._stage_buf) < nbytes:
            self._release_stage()
            mm = mmap.mmap(-1, nbytes)
            self._stage_mm = mm
            self._stage_buf = np.frombuffer(mm, np.uint8, nbytes)
        return self._stage_buf[:nbytes]

    def _release_stage(self) -> None:
        self._stage_buf = None
        mm, self._stage_mm = self._stage_mm, None
        if mm is not None:
            try:
                mm.close()
            except BufferError:
                # A caller's exception traceback still holds a view; Python unmaps on GC.
                pass

    @property
    def used_pages(self) -> int:
        return self.file_pages - len(self._free)

    def _alloc(self, n: int) -> tuple[int, ...]:
        take = [heapq.heappop(self._free) for _ in range(min(n, len(self._free)))]
        grow = range(self.file_pages, self.file_pages + n - len(take))
        self.file_pages += len(grow)
        return tuple(sorted((*take, *grow)))

    def free(self, rec: Record) -> None:
        for p in rec.pages:
            heapq.heappush(self._free, p)

    def write(self, parts: Sequence) -> Record:
        """Store the concatenation of parts (C-contiguous buffers) and return its record.

        Refuses before allocating anything when the write would leave the store's
        filesystem below `free_floor` (2 GiB by default): a spill that would fill
        the disk fails whole, never partially."""
        views = [memoryview(p).cast("B") for p in parts]
        n = sum(v.nbytes for v in views)
        aligned_len = _io_bytes(n)
        free = _free_disk_bytes(self.directory)
        if free - aligned_len < self.free_floor:
            raise KVWriteError(
                errno.ENOSPC,
                f"KV spill refuses a {n}-byte record ({aligned_len} bytes aligned): "
                f"{free} bytes free would cross the {self.free_floor}-byte floor",
            )
        pages = self._alloc(-(-n // self.page))
        with self._stage_lock:
            buf = self._write_stage(aligned_len)
            if aligned_len:
                dst_mv = memoryview(buf)
                try:
                    o = 0
                    for v in views:
                        if v.nbytes:
                            dst_mv[o : o + v.nbytes] = v
                            o += v.nbytes
                finally:
                    dst_mv.release()
                if aligned_len > n:
                    buf[n:aligned_len] = 0
            crc, windows = _crc32_chunks(buf[:n])
            rec = Record(pages, n, crc, windows)
            try:
                for i, first, count in _runs(pages):
                    # The slice clips the last run to the aligned payload
                    # without changing any of the allocated page offsets.
                    self._io(os.pwrite, buf[i * self.page : (i + count) * self.page], first * self.page)
            except BaseException:
                self.free(rec)
                raise
        self.bytes_written += aligned_len
        return rec

    def read(self, rec: Record) -> np.ndarray:
        """The record's bytes, on a page-aligned buffer of their own; raises if their CRC-32 differs."""
        aligned_len = _io_bytes(rec.nbytes)
        buf = aligned(aligned_len)
        try:
            for i, first, count in _runs(rec.pages):
                self._io(lambda fd, mv, off: os.preadv(fd, [mv], off), buf[i * self.page : (i + count) * self.page],
                         first * self.page)
        except OSError as e:
            raise KVReadError(e.errno, f"NVMe KV read failed: {e}") from e
        with self._count:
            self.bytes_read += aligned_len
        data = buf[: rec.nbytes]
        _verify_crc(data, rec)
        return data

    def _io(self, call, buf: np.ndarray, offset: int) -> None:
        mv = memoryview(buf)
        try:
            done = 0
            while done < len(mv):
                n = call(self.fd, mv[done:], offset + done)
                if n <= 0:
                    raise OSError(errno.EIO, f"KV page I/O stopped at byte {offset + done}")
                done += n
        finally:
            mv.release()

    def close(self) -> None:
        self._release_stage()
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


@dataclass(frozen=True)
class _Array:
    name: str
    dtype: str
    shape: tuple[int, ...]
    offset: int


def _layout(pair: tuple[EncodedTensor, EncodedTensor]):
    """Byte parts for one layer's K and V, and the metadata that reads them back."""
    parts, metas, o = [], [], 0
    for t in pair:
        arrays = []
        for name in sorted(t.data):
            a = np.ascontiguousarray(t.data[name])
            pad = -o % _PAD
            if pad:
                parts.append(bytes(pad))
                o += pad
            arrays.append(_Array(name, a.dtype.str, a.shape, o))
            parts.append(a)
            o += a.nbytes
        metas.append((replace(t, data={}, params=dict(t.params)), tuple(arrays)))
    return parts, tuple(metas)


def _rebuild(data: np.ndarray, metas) -> tuple[EncodedTensor, EncodedTensor]:
    out = []
    for shell, arrays in metas:
        tensors = {}
        for a in arrays:
            dt = np.dtype(a.dtype)
            count = int(np.prod(a.shape, dtype=np.int64))
            tensors[a.name] = np.frombuffer(data, dt, count, a.offset).reshape(a.shape)
        out.append(replace(shell, data=tensors, params=dict(shell.params)))
    return out[0], out[1]


class SpilledLayers(Sequence):
    """A prefix's layers on disk. `layers[i]` reads layer i, or takes it from the read-ahead.

    A failed layer read (a corrupt or partial record) rolls the whole restore
    back: the read-ahead is drained, the records are freed from the store and
    every later access raises KVReadError - half a prefix is never served."""

    def __init__(self, store: BlockStore, pool: ThreadPoolExecutor, depth: int, records, metas):
        self._store, self._pool, self._depth = store, pool, depth
        self._records, self._metas = records, metas
        self._ahead: dict[int, Future] = {}
        self._next = 0
        self._broken: str | None = None
        self.nbytes = sum(r.nbytes for r in records)

    def __len__(self) -> int:
        return len(self._records)

    def _fill(self) -> None:
        while self._next < len(self._records) and len(self._ahead) < self._depth:
            self._ahead[self._next] = self._pool.submit(self._store.read, self._records[self._next])
            self._next += 1

    def prefetch(self) -> None:
        """Start reading from layer 0, at most `depth` layers ahead of the consumer."""
        self.drain()
        self._next = 0
        self._fill()

    def __getitem__(self, i):  # type: ignore[override]
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        if self._broken is not None:
            raise KVReadError(errno.EIO, self._broken)
        if not -len(self) <= i < len(self):
            raise IndexError(i)
        i %= len(self)
        job = self._ahead.pop(i, None)
        try:
            data = job.result() if job is not None else self._store.read(self._records[i])
        except KVReadError as e:
            self.rollback(str(e))
            raise
        if job is not None:
            self._fill()
        return _rebuild(data, self._metas[i])

    def drain(self) -> None:
        """Wait for every read in flight; their bytes are dropped."""
        jobs, self._ahead = list(self._ahead.values()), {}
        for job in jobs:
            job.exception()

    def rollback(self, reason: str) -> None:
        """Discard a partial restore: drain read-ahead, free the pages, refuse later reads."""
        self._broken = f"spilled prefix rolled back after a failed restore: {reason}"
        self.drain()
        for rec in self._records:
            self._store.free(rec)
        self._records = ()

    def release(self) -> None:
        self.drain()
        for rec in self._records:
            self._store.free(rec)
        self._records = ()


class PrefixSpill:
    """Writes resident prefixes to a BlockStore and frees them; read-ahead runs `depth` layers deep."""

    def __init__(self, store: BlockStore, depth: int = 2):
        if depth < 0:
            raise ValueError("depth must be nonnegative")
        self.store, self.depth = store, depth
        self._pool = ThreadPoolExecutor(max(depth, 1), thread_name_prefix="xkv-kv-read")

    def spill(self, prefix: _Prefix) -> _Prefix:
        """The same prefix with its layers on disk; the caller drops the in-memory one."""
        records, metas = [], []
        try:
            for pair in prefix.layers:
                parts, meta = _layout(pair)
                records.append(self.store.write(parts))
                metas.append(meta)
        except BaseException:
            for rec in records:
                self.store.free(rec)
            raise
        layers = SpilledLayers(self.store, self._pool, self.depth, tuple(records), tuple(metas))
        return _Prefix(prefix.layout, prefix.tokens, layers, prefix.desc)

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        self.store.close()


def release(prefix: _Prefix | None) -> None:
    """Free a spilled prefix's pages; a prefix held in memory needs nothing."""
    layers = getattr(prefix, "layers", None)
    close = getattr(layers, "release", None)  # SpilledLayers frees its pages; cold_store.ColdLayers its mapping
    if callable(close):
        close()
