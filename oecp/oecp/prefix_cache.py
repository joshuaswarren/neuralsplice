"""Persistent, exact-prefix storage for validated OECP-1 snapshots (SPEC §5.2).

Pass the state descriptor, weight quantization and the prefix token IDs (not
any tail) to put/get. Use a model_id identifying the exact weights. Payloads
are opaque bytes; the caller still validates state before publishing/importing.
Use a private local POSIX directory, with the same byte budget for all writers.
The directory is the index: no resident tokens, payloads or mappings.
"""

import hashlib
import json
import os
import re
import shutil
import stat
import struct
import sys
import tempfile
import time
import zlib
from array import array
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path

_FORMAT = (b"OECPKV01", 1)
_HEADER = struct.Struct("<8sI32s32sQI")  # magic, version, state fingerprint, token SHA-256, size, CRC-32
_FREE_FLOOR = 2 << 30  # Same free-space reserve as XKV's SSD tier.
_COMPARE_BYTES = 64 << 10
_NATIVE_LE_U32 = sys.byteorder == "little" and array("I").itemsize == 4


def _token_bytes(tokens: Sequence[int]) -> bytes | array:
    # Avoid expanding long prefixes into arguments. array() treats bytes as raw storage, not IDs.
    if _NATIVE_LE_U32 and type(tokens) in (list, tuple):
        try:
            return array("I", tokens)
        except (TypeError, OverflowError) as exc:
            raise struct.error(str(exc)) from exc
    return struct.pack(f"<{len(tokens)}I", *tokens)


def _key(descriptor: dict, quant: str, tokens: Sequence[int]) -> tuple[bytes, bytes]:
    identity = (descriptor["model_id"], quant, descriptor["vocab_fingerprint"], descriptor["prefix_hash"])
    if not all(isinstance(s, str) and s for s in identity):
        raise ValueError("missing prefix identity")
    layout = (
        descriptor["oecp_state_version"],
        descriptor["pos0"],
        descriptor["rope"],
        descriptor["default_kv_format"],
        descriptor["layers"],
    )
    state = json.dumps(identity + layout, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(state.encode()).digest(), hashlib.sha256(_token_bytes(tokens)).digest()


def _record_size(path: Path) -> int | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    return info.st_size if stat.S_ISREG(info.st_mode) else None


def _matches(path: Path, header: bytes, payload: bytes) -> bool:
    with path.open("rb") as src:
        if src.read(len(header)) != header:
            return False
        # A matching CRC cannot prove byte equality. Compare without a second snapshot in memory.
        block = memoryview(bytearray(min(len(payload), _COMPARE_BYTES)))
        offset = 0
        while offset < len(payload):
            n = src.readinto(block)
            if not n or not payload.startswith(block[:n], offset):
                return False
            offset += n
        return True


def _read(path: Path, key: tuple[bytes, bytes], size: int) -> bytes | None:
    with path.open("rb") as src:
        header = src.read(_HEADER.size)
        if len(header) != _HEADER.size:
            return None
        *identity, length, crc = _HEADER.unpack(header)
        if tuple(identity) != (*_FORMAT, *key) or length != size - _HEADER.size:
            return None
        payload = src.read(length)
        if len(payload) != length or zlib.crc32(payload) != crc:
            return None
        return payload


def _touch(path: str | Path) -> None:
    # Use the same clock for hits and writes, even on kernels with coarse default mtimes.
    now = time.time_ns()
    os.utime(path, ns=(now, now))


class PrefixCache:
    """Disk LRU bounded by total published file bytes, including headers."""

    def __init__(self, directory: str | Path, *, max_bytes: int):
        if not isinstance(max_bytes, int) or max_bytes <= 0:
            raise ValueError("max_bytes must be a positive integer")
        self._limit = max_bytes
        self._stats: dict[str, int] = dict.fromkeys((
            "prefix_hits", "prefix_misses", "prefix_bytes_read", "prefix_writes",
            "prefix_write_reuses", "prefix_evictions", "prefix_corruptions",
        ), 0)
        self._root = Path(directory).absolute()
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self._locked():
            for orphan in self._root.glob(".oecp-*.tmp"):
                orphan.unlink()
            self._trim(self._limit)

    @contextmanager
    def _locked(self):
        import fcntl

        fd = os.open(self._root, os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield fd
        finally:
            os.close(fd)

    def stats(self) -> dict[str, int]:
        """Instance-local counters. Reading a snapshot does not prove an engine imported it."""
        with self._locked():
            return self._stats.copy()

    def _path(self, key: tuple[bytes, bytes]) -> Path:
        digest = hashlib.sha256(b"".join(key)).hexdigest()
        return self._root / f"oecp-{digest}.kv"

    def _trim(self, budget: int, replacing: Path | None = None) -> None:
        entries = []
        for path in self._root.iterdir():
            if path == replacing or not re.fullmatch(r"oecp-[0-9a-f]{64}\.kv", path.name):
                continue
            info = path.lstat()
            if stat.S_ISREG(info.st_mode):
                entries.append((info.st_mtime_ns, path, info.st_size))
                budget -= info.st_size
        if budget < 0:
            for _, path, size in sorted(entries):
                path.unlink()
                self._stats["prefix_evictions"] += 1
                budget += size
                if budget >= 0:
                    break

    def put(self, descriptor: dict, quant: str, tokens: Sequence[int], payload: bytes) -> bool:
        """Atomically publish, or return False if the record exceeds either budget."""
        if not isinstance(payload, bytes):
            raise TypeError("payload must be bytes")
        size = _HEADER.size + len(payload)
        if size > self._limit:
            return False
        key = _key(descriptor, quant, tokens)
        path = self._path(key)
        header = _HEADER.pack(*_FORMAT, *key, len(payload), zlib.crc32(payload))
        with self._locked() as fd:
            if shutil.disk_usage(self._root).free < _FREE_FLOOR + size:
                return False
            if _record_size(path) == size and _matches(path, header, payload):
                _touch(path)
                self._stats["prefix_write_reuses"] += 1
                return True
            with tempfile.NamedTemporaryFile(dir=self._root, prefix=".oecp-", suffix=".tmp", delete=False) as tmp:
                try:
                    tmp.write(header)
                    tmp.write(payload)
                    tmp.flush()
                    _touch(tmp.name)
                    os.fsync(tmp.fileno())
                    self._trim(self._limit - size, replacing=path)
                    os.replace(tmp.name, path)
                    os.fsync(fd)
                    self._stats["prefix_writes"] += 1
                finally:
                    Path(tmp.name).unlink(missing_ok=True)
        return True

    def get(self, descriptor: dict, quant: str, tokens: Sequence[int]) -> bytes | None:
        """Return a verified snapshot. Missing or damaged records are cache misses."""
        key = _key(descriptor, quant, tokens)
        path = self._path(key)
        with self._locked():
            size = _record_size(path)
            payload = _read(path, key, size) if size is not None and size <= self._limit else None
            if payload is None:
                self._stats["prefix_misses"] += 1
                if size is not None:
                    path.unlink()
                    self._stats["prefix_corruptions"] += 1
            else:
                _touch(path)
                self._stats["prefix_hits"] += 1
                self._stats["prefix_bytes_read"] += len(payload)
            return payload
