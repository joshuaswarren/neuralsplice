"""A restart-durable tier for the decode node's shared prefix.

`ssd_kv.BlockStore` keeps a spilled prefix in one unlinked file, so it dies with the process:
a restarted decode node asks the prefill node for the whole prefix again. This tier keeps the
prefix in a named directory that outlives the process, so the first request after a restart
still offers the digest of KV it already holds.

    DIR/<prefix_hash>.bin    the token ids, then every layer's K and V bytes
    DIR/<prefix_hash>.json   the manifest: format, key, origin, descriptor, layout, layer map, bytes, digest

The protocol follows oxil's NVMe tier (github.com/zach0028/oxil, Apache-2.0). Entries are
content-addressed. The data file is written to a hidden temp path, fsynced and renamed. The
manifest is written last, so an entry exists only once its manifest does and a cold start reads
manifests only. The digest is verified before any byte is used. The manifest's mtime is touched
on use, and a byte budget evicts oldest-used entries first. oxil hashes with Blake3; the standard
library has none, so this uses sha256.

Nothing here decides whether a prefix may be reused. `node.fetch` offers the stored digest to the
prefill node, which streams a tail only when the KV it would send has that digest. An entry kept
from one peer is therefore as safe to offer another: it hits only when the KV is identical.

Only a prefix that has answered a hit is written. One that no second request extends is never
read again, so writing it would only cost the request that created it. One process owns a
directory at a time, and a write that would leave less than the free-disk floor is refused, as
the spill tier refuses one.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import json
import mmap
import os
import queue
import secrets
import shutil
import struct
import sys
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .desc import Descriptor
from .ssd_kv import FREE_DISK_FLOOR, KVReadError, KVWriteError, _Array, _layout, _rebuild
from .tensor import EncodedTensor
from .wire import _Prefix

FORMAT = 1
_READ = 4 << 20
_QUEUE = 2


def _sha256(path: Path) -> str:
    """The digest of a file, streamed in 4 MiB blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_READ):
            h.update(chunk)
    return h.hexdigest()


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _plain(value):
    """`value` with every tuple and numpy scalar made JSON-round-trippable."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _tupled(value):
    """A JSON list back to the tuple layout that `_prefix_layout` compares against."""
    return tuple(_tupled(v) if isinstance(v, list) else v for v in value)


def _encode(metas) -> list:
    """One layer map as JSON: per tensor its shell, then where each array sits in the layer's bytes."""
    return [
        {
            "encoding": shell.encoding,
            "shape": list(shell.shape),
            "dim_order": shell.dim_order,
            "hadamard": int(shell.hadamard),
            "params": _plain(shell.params),
            "arrays": [{"name": a.name, "dtype": a.dtype, "shape": list(a.shape), "offset": a.offset} for a in arrays],
        }
        for shell, arrays in metas
    ]


def _decode(blob: list) -> tuple:
    out = []
    for e in blob:
        shell = EncodedTensor(e["encoding"], tuple(e["shape"]), e["dim_order"], int(e["hadamard"]), {},
                             dict(e["params"]))
        arrays = tuple(_Array(a["name"], a["dtype"], tuple(a["shape"]), int(a["offset"])) for a in e["arrays"])
        out.append((shell, arrays))
    return tuple(out)


@dataclass(frozen=True)
class Manifest:
    model_id: str
    prefix_hash: str
    addr: tuple[str, int]
    nbytes: int
    sha256: str
    tokens: int
    layout: tuple
    metas: tuple
    spans: tuple[tuple[int, int], ...]
    # the reply's descriptor as JSON: a seeded snapshot can be sliced, as an in-memory one can
    desc: str | None = None


def _read(path: Path) -> Manifest | None:
    try:
        blob = json.loads(path.read_text(encoding="utf-8"))
        if blob["format"] != FORMAT:
            return None
        host, port = blob.get("addr")
        m = Manifest(
            str(blob.get("model_id")), str(blob.get("prefix_hash")), (str(host), int(port)),
            int(blob["nbytes"]), str(blob["sha256"]), int(blob["tokens"]), _tupled(blob["layout"]),
            _decode(blob["layers"]), tuple((int(o), int(n)) for o, n in blob["spans"]), blob.get("desc"),
        )
        if len(m.metas) != 2 * len(m.spans):  # a map for K and one for V, per layer
            return None
        for o, n in m.spans:  # a negative or overflowing span is corruption: cache-miss it, never ValueError
            if o < 0 or n < 0 or o + n > m.nbytes:
                return None
        return m
    except (OSError, ValueError, KeyError, TypeError):
        return None


class ColdLayers(Sequence):
    """A stored prefix's layers over a read-only mapping of its file.

    `layers[i]` rebuilds layer i in place; nothing is copied. The file's digest is checked on a
    thread of its own from the moment the entry is seeded, and the first layer read waits for
    that check. A file that no longer matches its manifest raises KVReadError and is dropped
    from the store, so it cannot fail again after the next restart.
    """

    def __init__(self, store: ColdStore, prefix_hash: str, spans: tuple[tuple[int, int], ...], metas: tuple):
        self._store, self._hash = store, prefix_hash
        fd = os.open(store.data_file(prefix_hash), os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        self._map = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)  # the mapping keeps the file open on its own
        os.close(fd)
        (n,) = struct.unpack_from("<I", self._map, 0)
        self.tokens = self._map[4 : 4 + n]
        self._spans = spans
        self._metas = tuple((metas[2 * i], metas[2 * i + 1]) for i in range(len(spans)))  # K and V per layer
        self.nbytes = sum(count for _, count in spans)
        self._checked, self._defect = threading.Event(), ""
        threading.Thread(target=self._verify, name="xkv-cold-verify", daemon=True).start()

    def _verify(self) -> None:
        try:
            if _sha256(self._store.data_file(self._hash)) != self._store.digest(self._hash):
                self._defect = "failed its sha256"
        except OSError as e:
            self._defect = f"cannot be read: {e}"
        if self._defect:
            self._store.discard(self._hash)
        self._checked.set()

    def _join(self) -> None:
        self._checked.wait()
        if self._defect:
            raise KVReadError(errno.EIO, f"cold KV {self._hash[:12]} {self._defect}")

    def __len__(self) -> int:
        return len(self._spans) if self._map is not None else 0  # released: nothing to read

    def prefetch(self) -> None:
        """Join the digest check, then ask for the whole file at once: the prefix streams off
        the disk while the tail crosses the network."""
        self._join()
        if hasattr(self._map, "madvise"):
            self._map.madvise(mmap.MADV_WILLNEED)

    def __getitem__(self, i):  # type: ignore[override]
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        if not -len(self) <= i < len(self):
            raise IndexError(i)
        self._join()
        offset, count = self._spans[i % len(self)]
        return _rebuild(np.frombuffer(self._map, np.uint8, count, offset), self._metas[i % len(self)])

    def release(self) -> None:
        # the verifier reads the file through a handle of its own, so a miss never waits on it
        mapping, self._map = self._map, None
        # a rebuilt tensor may still be referenced: the mapping then closes when the last of them goes
        with contextlib.suppress(BufferError):
            mapping.close()
        self._store._unmap(self._hash)


class ColdStore:
    """Keeps the prefixes that answered a hit in `directory`, across restarts, within `max_bytes` (0: no budget)."""

    def __init__(self, directory: str, *, max_bytes: int = 0, free_disk_floor: int = FREE_DISK_FLOOR):
        if max_bytes < 0 or free_disk_floor < 0:
            raise ValueError("max_bytes and free_disk_floor must be nonnegative")
        self.root, self.max_bytes, self.free_floor = Path(directory), int(max_bytes), int(free_disk_floor)
        self.root.mkdir(parents=True, exist_ok=True)
        self._owned = os.open(self.root / ".lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(self._owned, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(self._owned)
            raise ValueError(f"cold store {directory} is already in use") from None
        self._lock = threading.Lock()
        self._index: dict[str, Manifest] = {}
        self._live: set[str] = set()  # entries whose file a seeded prefix still maps
        self._queued: set[str] = set()  # entries waiting for the writer or being written
        self._jobs: list[threading.Event] = []
        self._queue: queue.Queue = queue.Queue(maxsize=_QUEUE)
        self._writer = threading.Thread(target=self._write_loop, name="xkv-cold-writer", daemon=True)
        self._writer.start()
        self.scan()

    def data_file(self, prefix_hash: str) -> Path:
        return self.root / f"{prefix_hash}.bin"

    def manifest_file(self, prefix_hash: str) -> Path:
        return self.root / f"{prefix_hash}.json"

    def scan(self) -> dict[str, Manifest]:
        """Index the directory by reading manifests only, and sweep what a crash or a killed write
        leaves behind: a temp file, data that never got its manifest, a manifest whose data is
        gone or changed length."""
        self.settle()  # a write in flight owns its temp file; never sweep it
        index: dict[str, Manifest] = {}
        with self._lock:
            for path in sorted(self.root.iterdir()):
                if path.name == ".lock":
                    continue
                if path.name.startswith(".") and path.name.endswith(".tmp"):
                    # a writer temp: .<64 hex>.<8 hex>.tmp or .<64 hex>.manifest.<8 hex>.tmp;
                    # only sweep names the writer actually mints so foreign .tmp files survive
                    body = path.name[1:-4].split(".")
                    if (len(body) in (2, 3) and len(body[0]) == 64
                            and all(ch in "0123456789abcdef" for ch in body[0].lower())
                            and (len(body) == 2 or body[1] == "manifest")
                            and len(body[-1]) == 8
                            and all(ch in "0123456789abcdef" for ch in body[-1])):
                        path.unlink(missing_ok=True)
                    continue
                stem, dot, ext = path.name.rpartition(".")
                if not dot or ext not in ("bin", "json"):
                    continue  # not ours: .keep, model.bin and friends are never touched
                if not (len(stem) == 64 and all(ch in "0123456789abcdef" for ch in stem.lower())):
                    continue  # not a content-addressed stem: settings.json etc. are never touched
                if stem.startswith("."):
                    path.unlink(missing_ok=True)  # a temp write of ours that did not finish
                    continue
                data, manifest = self.data_file(stem), self.manifest_file(stem)
                if ext == "bin" and not manifest.is_file():
                    path.unlink(missing_ok=True)  # its manifest was never written
                elif ext == "json":
                    m = _read(manifest)
                    if m is None or m.prefix_hash != stem or not data.is_file() or data.stat().st_size != m.nbytes:
                        data.unlink(missing_ok=True)
                        manifest.unlink(missing_ok=True)
                    else:
                        index[stem] = m
            self._index = index
        return dict(index)

    def seed(self, addr, prefix_cache: dict, slots: int = 4) -> set:
        """After a restart, fill `prefix_cache[addr]` with up to `slots` entries, least recently used first,
        each a `_Prefix` whose layers are read from disk. Returns the keys it seeded.

        The entries this node used from `addr` come first. When it kept none for this peer, the most
        recent entries from any peer are offered instead: a prefill node streams a tail only for a
        digest of the KV it would itself send, so an entry from another peer is as safe to offer.
        """
        def stamp(key: str) -> int:
            try:
                return self.manifest_file(key).stat().st_mtime_ns
            except OSError:
                return 0

        with self._lock:
            mine = [key for key, m in self._index.items() if m.addr == tuple(addr)]
            keys = sorted(mine or list(self._index), key=stamp)[-slots:]
            found = [(key, self._index[key]) for key in keys]
            self._live.update(keys)
        seeded = OrderedDict()
        for key, m in found:
            try:
                desc = Descriptor.from_json(m.desc.encode()) if m.desc else None
            except ValueError:
                self.discard(key)  # one unreadable descriptor costs its own entry, never the request
                continue
            try:
                layers = ColdLayers(self, key, m.spans, m.metas)
            except (OSError, ValueError):  # data gone or a corrupted partial: degrade to a cache miss,
                self.discard(key)           # never KVReadError/FileNotFoundError out of seeding
                continue
            seeded[(m.model_id, key)] = _Prefix(m.layout, layers.tokens, layers, desc)
        if seeded:
            prefix_cache[addr] = seeded
        return set(seeded)

    def remember(self, key: tuple[str, str], prefix: _Prefix, addr) -> bool:
        """Queue `prefix` for a durable write on the writer thread. False when it is already stored,
        already queued, or the writer is two files behind."""
        _, prefix_hash = key
        done = threading.Event()
        with self._lock:
            if prefix_hash in self._index or prefix_hash in self._queued:
                return False
            try:
                self._queue.put_nowait((key[0], prefix_hash, prefix, tuple(addr), done))
            except queue.Full:
                full = True
            else:
                self._queued.add(prefix_hash)
                self._jobs.append(done)
                full = False
        if full:
            print("xkv: cold store busy, prefix not kept across restarts", file=sys.stderr, flush=True)
            return False
        return True

    def touch(self, prefix_hash: str) -> None:
        """Mark an entry most recently used: the eviction order is the manifest's mtime."""
        with contextlib.suppress(OSError):
            os.utime(self.manifest_file(prefix_hash), None)

    def digest(self, prefix_hash: str) -> str | None:
        with self._lock:
            m = self._index.get(prefix_hash)
        return m.sha256 if m is not None else None

    def discard(self, prefix_hash: str) -> None:
        """Drop an entry that failed on disk."""
        with self._lock:
            self._index.pop(prefix_hash, None)
            self._live.discard(prefix_hash)
        self.data_file(prefix_hash).unlink(missing_ok=True)
        self.manifest_file(prefix_hash).unlink(missing_ok=True)

    def settle(self) -> None:
        """Wait for every durable write still in flight. `node.fetch` calls this before it touches the
        prefix cache, so no prefix is read by two threads or released under its writer."""
        with self._lock:
            jobs = list(self._jobs)
        for done in jobs:
            while not done.wait(1.0):
                if not self._writer.is_alive():
                    with self._lock:  # nothing will finish these; a later hit queues the write again
                        self._jobs.clear()
                        self._queued.clear()
                    return
        with self._lock:
            self._jobs = [job for job in self._jobs if not job.is_set()]

    def close(self) -> None:
        """Finish the writes in flight, stop the writer, release the directory."""
        self._queue.put(None)
        self._writer.join(timeout=300)
        self.settle()
        fcntl.flock(self._owned, fcntl.LOCK_UN)
        os.close(self._owned)

    def _unmap(self, prefix_hash: str) -> None:
        with self._lock:
            self._live.discard(prefix_hash)

    def _write_loop(self) -> None:
        while (job := self._queue.get()) is not None:
            model_id, prefix_hash, prefix, addr, done = job
            try:
                self._write(model_id, prefix_hash, prefix, addr)
            except Exception as e:  # the KV is good; a request never depends on this write
                print(f"xkv: prefix not kept across restarts: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            finally:
                with self._lock:
                    self._queued.discard(prefix_hash)
                done.set()

    def _write(self, model_id: str, prefix_hash: str, prefix: _Prefix, addr: tuple[str, int]) -> None:
        data = self.data_file(prefix_hash)
        tmp = self.root / f".{prefix_hash}.{secrets.token_hex(4)}.tmp"
        try:
            digest, spans, metas, pos = hashlib.sha256(), [], [], 0
            with open(tmp, "wb") as f:
                for part in (struct.pack("<I", len(prefix.tokens)), prefix.tokens):
                    view = memoryview(part).cast("B")
                    f.write(view)
                    digest.update(view)
                    pos += view.nbytes
                for pair in prefix.layers:
                    parts, meta = _layout(pair)
                    start = pos
                    for piece in parts:
                        view = memoryview(piece).cast("B")
                        f.write(view)
                        digest.update(view)
                        pos += view.nbytes
                    spans.append((start, pos - start))
                    metas.extend(meta)  # one map for K, one for V
                    f.flush()
                    if shutil.disk_usage(self.root).free < self.free_floor:
                        raise KVWriteError(
                            errno.ENOSPC,
                            f"cold KV refuses to keep {prefix_hash[:12]}: fewer than "
                            f"{self.free_floor} bytes would stay free",
                        )
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, data)
            _fsync_dir(self.root)
        except OSError:
            tmp.unlink(missing_ok=True)
            raise
        desc = prefix.desc.to_json().decode() if prefix.desc is not None else None
        m = Manifest(model_id, prefix_hash, addr, pos, digest.hexdigest(), len(prefix.tokens) // 4,
                     tuple(prefix.layout), tuple(metas), tuple(spans), desc)
        self._put(m)
        with self._lock:
            self._index[prefix_hash] = m
        self._enforce(keep=prefix_hash)

    def _put(self, m: Manifest) -> None:
        """The manifest, last: until it lands the entry does not exist."""
        blob = {
            "format": FORMAT, "model_id": m.model_id, "prefix_hash": m.prefix_hash, "addr": list(m.addr),
            "nbytes": m.nbytes, "sha256": m.sha256, "tokens": m.tokens, "layout": list(m.layout),
            "spans": [list(span) for span in m.spans], "layers": _encode(m.metas), "desc": m.desc,
        }
        tmp = self.root / f".{m.prefix_hash}.manifest.{secrets.token_hex(4)}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(blob, f, separators=(",", ":"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.manifest_file(m.prefix_hash))
        _fsync_dir(self.root)

    def _enforce(self, keep: str) -> list[str]:
        """Evict oldest-used entries until the directory fits `max_bytes`. `keep` and every entry
        a seeded prefix still maps stay."""
        if not self.max_bytes:
            return []
        evicted = []
        with self._lock:
            total = sum(m.nbytes for m in self._index.values())
            for key in sorted(self._index, key=lambda h: (self._mtime(h), h)):
                if total <= self.max_bytes:
                    break
                if key == keep or key in self._live:
                    continue
                total -= self._index.pop(key).nbytes
                self.data_file(key).unlink(missing_ok=True)
                self.manifest_file(key).unlink(missing_ok=True)
                evicted.append(key)
        return evicted

    def _mtime(self, prefix_hash: str) -> int:
        try:
            return self.manifest_file(prefix_hash).stat().st_mtime_ns
        except OSError:
            return 0
