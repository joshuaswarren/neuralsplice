"""OECP-1.0 Non-Coherent Shared-Memory Fabric (`cxl_shm`) transport binding.

Implements SPEC.md section 5.3 & section 8 invariants:
1. Pointer-free offset directory: every slot locator stores base-relative 64-bit byte
   offsets (never host virtual addresses).
2. Cache-line (64-byte) isolation for header lines, directory slots, and data payloads.
3. Two-tiered inter-node lock: fast node-local RLock for intra-host access plus coarse
   fabric-level lease (fcntl F_SETLK + header lease owner) for metadata mutation.
4. Software visibility barrier: explicit mmap flush (msync) before advancing publish_epoch
   and epoch/CRC verification on reads.
5. Strict 0600 file permissions (race-free umask 0177 + O_EXCL + fchmod 0600) and
   deterministic OECP_ERR_* mapping on magic/version/truncation/CRC/bounds/capacity errors.

Binary layout is bit-for-bit identical to oecp/c/oecp_shm.h & oecp/c/oecp_shm.c.
"""

from __future__ import annotations

import contextlib
import mmap
import os
import stat
import struct
import threading
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import (
    OECP_ERR_BUSY,
    OECP_ERR_CAPACITY,
    OECP_ERR_INTEGRITY,
    OECP_ERR_INTERNAL,
    OECP_ERR_INVALID_ARG,
    OECP_ERR_STATE_FORMAT,
    OECP_ERR_UNSUPPORTED,
    OecpError,
)

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]

CXL_MAGIC = b"OCXL"
CXL_VERSION = 1
CXL_CACHE_LINE = 64
CXL_DIR_OFFSET = 256
CXL_SLOT_BYTES = 64
CXL_DEFAULT_SLOTS = 32
CXL_PAGE_BYTES = 4096
CXL_SHM_MODE = 0o600
CXL_MAX_SLOTS_LIMIT = 4096

CXL_SLOT_VALID = 1 << 0
CXL_SLOT_SEALED = 1 << 1

# Cache line 0 (bytes 0..52): immutable region descriptor + CRC-32 over 0..48
_HDR0_STRUCT = struct.Struct("<4sIIIQQQQI")  # 52 bytes
# Cache line 1 (bytes 64..104): writer-owned epoch, lease, write cursor, active slots
_HDR1_STRUCT = struct.Struct("<QQQQQ")  # 40 bytes
# Cache line 2 (bytes 128..152): reader telemetry / barrier counters
_HDR2_STRUCT = struct.Struct("<QQQ")  # 24 bytes
# Directory slot (64 bytes exact, CRC-32 at offset 56 covers bytes 0..56)
_SLOT_STRUCT = struct.Struct("<QQQQQIIIIII")  # 64 bytes

_OFF_HDR1 = 64
_OFF_HDR2 = 128
_SLOT_CRC_COVER = 56
_HDR_CRC_COVER = 48

_UMASK_LOCK = threading.Lock()


def _align_up(value: int, align: int) -> int:
    return (value + (align - 1)) & ~(align - 1)


def _os_page_bytes() -> int:
    """Host VM page size for msync/mmap.flush (e.g. 16 KiB on Apple Silicon Linux/macOS)."""
    return max(CXL_PAGE_BYTES, mmap.PAGESIZE)


def is_cxl_shm_available() -> bool:
    """Return True iff POSIX mmap + 0600 file permissions are available on this host."""
    return os.name == "posix" and fcntl is not None


@dataclass(frozen=True)
class CxlHeaderInfo:
    version: int
    cache_line_bytes: int
    max_slots: int
    region_size: int
    dir_offset: int
    data_offset: int
    data_capacity: int
    publish_epoch: int
    fabric_lease_owner: int
    fabric_lease_seq: int
    write_cursor: int
    active_slots: int
    last_read_epoch: int
    flush_count: int
    invalidate_count: int


@dataclass(frozen=True)
class CxlSlotInfo:
    slot_id: int
    prefix_hash_lo: int
    data_offset: int
    payload_len: int
    epoch: int
    payload_crc32: int
    state_flags: int
    layer_index: int
    token_count: int


class CxlShmRegion:
    """POSIX mmap-backed OECP-1 `cxl_shm` zero-copy shared-memory region."""

    def __init__(
        self,
        path: Path,
        fd: int,
        mm: mmap.mmap,
        *,
        region_size: int,
        dir_offset: int,
        data_offset: int,
        data_capacity: int,
        max_slots: int,
    ) -> None:
        self.path = path
        self._fd = fd
        self._mm: mmap.mmap | None = mm
        self.region_size = region_size
        self.dir_offset = dir_offset
        self.data_offset = data_offset
        self.data_capacity = data_capacity
        self.max_slots = max_slots
        # Fast node-local lock (tier 1 of the two-tiered lock model).
        self._local_lock = threading.RLock()

    @classmethod
    def create(
        cls,
        path: str | Path,
        data_capacity: int,
        *,
        max_slots: int = CXL_DEFAULT_SLOTS,
        unlink_existing: bool = True,
    ) -> CxlShmRegion:
        """Create a new 0600-mode `cxl_shm` region file at `path`."""
        if not is_cxl_shm_available():
            raise OecpError(OECP_ERR_UNSUPPORTED, "cxl_shm requires a POSIX host with mmap/fcntl")
        p = Path(path)
        p_str = os.fspath(p)
        if not p_str or data_capacity <= 0:
            raise OecpError(OECP_ERR_INVALID_ARG, "path must be nonempty and data_capacity > 0")
        if max_slots <= 0:
            raise OecpError(OECP_ERR_INVALID_ARG, "max_slots must be positive")
        if max_slots > CXL_MAX_SLOTS_LIMIT:
            raise OecpError(OECP_ERR_CAPACITY, f"max_slots {max_slots} exceeds limit {CXL_MAX_SLOTS_LIMIT}")

        if os.path.lexists(p_str):
            st = os.lstat(p_str)
            if stat.S_ISLNK(st.st_mode):
                raise OecpError(OECP_ERR_INVALID_ARG, f"refusing symlink SHM path: {p_str}")
            if unlink_existing:
                if not stat.S_ISREG(st.st_mode):
                    raise OecpError(OECP_ERR_INVALID_ARG, f"refusing non-regular SHM path: {p_str}")
                os.unlink(p_str)

        p.parent.mkdir(parents=True, exist_ok=True)
        dir_bytes = CXL_DIR_OFFSET + max_slots * CXL_SLOT_BYTES
        data_offset = _align_up(dir_bytes, CXL_PAGE_BYTES)
        aligned_cap = _align_up(data_capacity, CXL_PAGE_BYTES)
        region_size = data_offset + aligned_cap

        with _UMASK_LOCK:
            old_umask = os.umask(0o177)
            try:
                fd = os.open(p_str, os.O_RDWR | os.O_CREAT | os.O_EXCL, CXL_SHM_MODE)
            except FileExistsError as exc:
                raise OecpError(OECP_ERR_BUSY, f"SHM region already exists: {p_str}") from exc
            except OSError as exc:
                raise OecpError(OECP_ERR_INTERNAL, f"failed to create SHM region: {exc}") from exc
            finally:
                os.umask(old_umask)

        try:
            os.fchmod(fd, CXL_SHM_MODE)
            os.ftruncate(fd, region_size)
            st = os.fstat(fd)
            if stat.S_IMODE(st.st_mode) != CXL_SHM_MODE:
                raise OecpError(OECP_ERR_INTEGRITY, f"SHM mode mismatch: {oct(stat.S_IMODE(st.st_mode))}")
            mm = mmap.mmap(fd, region_size, access=mmap.ACCESS_WRITE)
        except BaseException:
            os.close(fd)
            with contextlib.suppress(OSError):
                os.unlink(p_str)
            raise

        try:
            mm[0:data_offset] = b"\x00" * data_offset
            prefix = struct.pack(
                "<4sIIIQQQQ",
                CXL_MAGIC,
                CXL_VERSION,
                CXL_CACHE_LINE,
                max_slots,
                region_size,
                CXL_DIR_OFFSET,
                data_offset,
                aligned_cap,
            )
            hcrc = zlib.crc32(prefix) & 0xFFFFFFFF
            mm[0 : _HDR0_STRUCT.size] = prefix + struct.pack("<I", hcrc)
            os_page = _os_page_bytes()
            mm.flush(0, min(_align_up(data_offset, os_page), region_size))
        except BaseException:
            mm.close()
            os.close(fd)
            with contextlib.suppress(OSError):
                os.unlink(p_str)
            raise

        return cls(
            p,
            fd,
            mm,
            region_size=region_size,
            dir_offset=CXL_DIR_OFFSET,
            data_offset=data_offset,
            data_capacity=aligned_cap,
            max_slots=max_slots,
        )

    @classmethod
    def open(cls, path: str | Path, *, require_private_mode: bool = True) -> CxlShmRegion:
        """Open and strictly validate an existing `cxl_shm` region file."""
        if not is_cxl_shm_available():
            raise OecpError(OECP_ERR_UNSUPPORTED, "cxl_shm requires a POSIX host with mmap/fcntl")
        p = Path(path)
        p_str = os.fspath(p)
        try:
            st = os.lstat(p_str)
        except OSError as exc:
            raise OecpError(OECP_ERR_INVALID_ARG, f"SHM region missing: {p_str}") from exc
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise OecpError(OECP_ERR_INVALID_ARG, f"SHM path must be a regular file: {p_str}")
        if require_private_mode and stat.S_IMODE(st.st_mode) != CXL_SHM_MODE:
            raise OecpError(
                OECP_ERR_INTEGRITY,
                f"SHM file {p_str} has mode {oct(stat.S_IMODE(st.st_mode))}; OECP-1 requires 0o600",
            )
        if st.st_size < CXL_PAGE_BYTES:
            raise OecpError(OECP_ERR_INTEGRITY, f"truncated SHM file ({st.st_size} < {CXL_PAGE_BYTES})")

        fd = os.open(p_str, os.O_RDWR)
        try:
            fst = os.fstat(fd)
            if require_private_mode and stat.S_IMODE(fst.st_mode) != CXL_SHM_MODE:
                raise OecpError(
                    OECP_ERR_INTEGRITY,
                    f"SHM file {p_str} mode changed to {oct(stat.S_IMODE(fst.st_mode))}",
                )
            if fst.st_size < CXL_PAGE_BYTES:
                raise OecpError(OECP_ERR_INTEGRITY, f"truncated SHM file ({fst.st_size} < {CXL_PAGE_BYTES})")
            mm = mmap.mmap(fd, fst.st_size, access=mmap.ACCESS_WRITE)
        except BaseException:
            os.close(fd)
            raise

        try:
            max_slots, region_size, dir_offset, data_offset, data_cap = cls._validate_header(mm, fst.st_size)
        except BaseException:
            mm.close()
            os.close(fd)
            raise

        return cls(
            p,
            fd,
            mm,
            region_size=region_size,
            dir_offset=dir_offset,
            data_offset=data_offset,
            data_capacity=data_cap,
            max_slots=max_slots,
        )

    @staticmethod
    def _validate_header(mm: mmap.mmap, file_size: int) -> tuple[int, int, int, int, int]:
        if file_size < CXL_PAGE_BYTES:
            raise OecpError(OECP_ERR_INTEGRITY, "SHM file smaller than header page")
        raw = mm[0 : _HDR0_STRUCT.size]
        magic, version, cline, max_slots, region_size, dir_offset, data_offset, data_cap, stored_crc = (
            _HDR0_STRUCT.unpack(raw)
        )
        if magic != CXL_MAGIC:
            raise OecpError(OECP_ERR_INTEGRITY, f"bad cxl_shm magic: {magic!r}")
        if version != CXL_VERSION:
            raise OecpError(OECP_ERR_STATE_FORMAT, f"unsupported cxl_shm version: {version}")
        if cline != CXL_CACHE_LINE:
            raise OecpError(OECP_ERR_STATE_FORMAT, f"unsupported cache line size: {cline}")
        calc_crc = zlib.crc32(raw[:_HDR_CRC_COVER]) & 0xFFFFFFFF
        if calc_crc != stored_crc:
            raise OecpError(OECP_ERR_INTEGRITY, "cxl_shm header CRC-32 mismatch")
        if max_slots == 0 or max_slots > CXL_MAX_SLOTS_LIMIT or region_size > file_size or region_size < CXL_PAGE_BYTES:
            raise OecpError(OECP_ERR_INTEGRITY, "cxl_shm region_size bounds violation")
        if dir_offset < CXL_DIR_OFFSET or (dir_offset % CXL_CACHE_LINE) != 0:
            raise OecpError(OECP_ERR_STATE_FORMAT, f"unaligned dir_offset: {dir_offset}")
        if data_offset < CXL_PAGE_BYTES or (data_offset % CXL_PAGE_BYTES) != 0:
            raise OecpError(OECP_ERR_STATE_FORMAT, f"unaligned data_offset: {data_offset}")
        if data_offset > region_size or dir_offset > data_offset:
            raise OecpError(OECP_ERR_INTEGRITY, "cxl_shm directory/data bounds inconsistent")
        dir_bytes = max_slots * CXL_SLOT_BYTES
        if dir_bytes > data_offset - dir_offset or data_cap != region_size - data_offset:
            raise OecpError(OECP_ERR_INTEGRITY, "cxl_shm directory/data bounds inconsistent")
        return max_slots, region_size, dir_offset, data_offset, data_cap

    def _require_open(self) -> mmap.mmap:
        if self._mm is None:
            raise OecpError(OECP_ERR_INVALID_ARG, "CxlShmRegion is closed")
        return self._mm

    def _visibility_flush(self, offset: int, length: int) -> None:
        mm = self._require_open()
        if length <= 0:
            return
        os_page = _os_page_bytes()
        page_start = offset & ~(os_page - 1)
        page_end = min(_align_up(offset + length, os_page), self.region_size)
        mm.flush(page_start, page_end - page_start)

    @contextlib.contextmanager
    def _fabric_flock(self):
        """Tier-2 coarse cross-process lock over the region header page (POSIX F_SETLK)."""
        assert fcntl is not None
        try:
            fcntl.lockf(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB, CXL_PAGE_BYTES, 0)
        except BlockingIOError as exc:
            raise OecpError(OECP_ERR_BUSY, "cxl_shm fabric lock is held by another peer") from exc
        try:
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.lockf(self._fd, fcntl.LOCK_UN, CXL_PAGE_BYTES, 0)

    def _read_hdr1(self, mm: mmap.mmap) -> tuple[int, int, int, int, int]:
        return _HDR1_STRUCT.unpack_from(mm, _OFF_HDR1)

    def _write_hdr1(
        self,
        mm: mmap.mmap,
        publish_epoch: int,
        lease_owner: int,
        lease_seq: int,
        write_cursor: int,
        active_slots: int,
    ) -> None:
        _HDR1_STRUCT.pack_into(mm, _OFF_HDR1, publish_epoch, lease_owner, lease_seq, write_cursor, active_slots)

    def _read_hdr2(self, mm: mmap.mmap) -> tuple[int, int, int]:
        return _HDR2_STRUCT.unpack_from(mm, _OFF_HDR2)

    def _write_hdr2(self, mm: mmap.mmap, last_read_epoch: int, flush_count: int, invalidate_count: int) -> None:
        _HDR2_STRUCT.pack_into(mm, _OFF_HDR2, last_read_epoch, flush_count, invalidate_count)

    def header(self) -> CxlHeaderInfo:
        """Read current region header & telemetry after a visibility barrier."""
        with self._local_lock:
            mm = self._require_open()
            self._visibility_flush(0, CXL_PAGE_BYTES)
            _, version, cline, max_slots, region_size, dir_offset, data_offset, data_cap, _ = _HDR0_STRUCT.unpack_from(
                mm, 0
            )
            publish_epoch, lease_owner, lease_seq, write_cursor, active_slots = self._read_hdr1(mm)
            last_read_epoch, flush_count, invalidate_count = self._read_hdr2(mm)
            return CxlHeaderInfo(
                version=version,
                cache_line_bytes=cline,
                max_slots=max_slots,
                region_size=region_size,
                dir_offset=dir_offset,
                data_offset=data_offset,
                data_capacity=data_cap,
                publish_epoch=publish_epoch,
                fabric_lease_owner=lease_owner,
                fabric_lease_seq=lease_seq,
                write_cursor=write_cursor,
                active_slots=active_slots,
                last_read_epoch=last_read_epoch,
                flush_count=flush_count,
                invalidate_count=invalidate_count,
            )

    def acquire_lease(self, owner_id: int) -> None:
        """Acquire the coarse fabric-level lease for `owner_id` (fails with OECP_ERR_BUSY on contention)."""
        if owner_id <= 0:
            raise OecpError(OECP_ERR_INVALID_ARG, "owner_id must be a positive integer")
        with self._local_lock, self._fabric_flock():
            mm = self._require_open()
            epoch, cur_owner, lease_seq, cursor, active = self._read_hdr1(mm)
            if cur_owner not in (0, owner_id):
                raise OecpError(OECP_ERR_BUSY, f"fabric lease held by owner {cur_owner}")
            self._write_hdr1(mm, epoch, owner_id, lease_seq + 1, cursor, active)
            self._visibility_flush(0, CXL_PAGE_BYTES)

    def release_lease(self, owner_id: int) -> None:
        """Release the coarse fabric-level lease held by `owner_id`."""
        if owner_id <= 0:
            raise OecpError(OECP_ERR_INVALID_ARG, "owner_id must be a positive integer")
        with self._local_lock, self._fabric_flock():
            mm = self._require_open()
            epoch, cur_owner, lease_seq, cursor, active = self._read_hdr1(mm)
            if cur_owner not in (0, owner_id):
                raise OecpError(OECP_ERR_BUSY, f"cannot release lease held by owner {cur_owner}")
            self._write_hdr1(mm, epoch, 0, lease_seq, cursor, active)
            self._visibility_flush(0, CXL_PAGE_BYTES)

    def publish(
        self,
        slot_id: int,
        payload: bytes | bytearray | memoryview,
        *,
        owner_id: int = 1,
        prefix_hash_lo: int = 0,
        layer_index: int = 0,
        token_count: int = 0,
    ) -> CxlSlotInfo:
        """Publish `payload` at a 64-byte aligned base-relative offset with visibility barriers."""
        if owner_id <= 0 or slot_id <= 0:
            raise OecpError(OECP_ERR_INVALID_ARG, "owner_id and slot_id must be positive integers")
        data = memoryview(payload).cast("B")
        plen = len(data)
        aligned_len = max(_align_up(plen, CXL_CACHE_LINE), CXL_CACHE_LINE)

        with self._local_lock, self._fabric_flock():
            mm = self._require_open()
            epoch, cur_owner, lease_seq, cursor, active = self._read_hdr1(mm)
            if cur_owner not in (0, owner_id):
                raise OecpError(OECP_ERR_BUSY, f"fabric lease held by owner {cur_owner}")
            had_lease = cur_owner == owner_id
            if not had_lease:
                lease_seq += 1
                self._write_hdr1(mm, epoch, owner_id, lease_seq, cursor, active)

            try:
                free_idx: int | None = None
                for i in range(self.max_slots):
                    off = self.dir_offset + i * CXL_SLOT_BYTES
                    (existing_id,) = struct.unpack_from("<Q", mm, off)
                    if existing_id == slot_id:
                        raise OecpError(OECP_ERR_BUSY, f"slot_id {slot_id} already published")
                    if existing_id == 0 and free_idx is None:
                        free_idx = i
                if free_idx is None:
                    raise OecpError(OECP_ERR_CAPACITY, f"all {self.max_slots} cxl_shm directory slots are full")
                if (
                    (cursor % CXL_CACHE_LINE) != 0
                    or cursor > self.data_capacity
                    or aligned_len > self.data_capacity - cursor
                ):
                    raise OecpError(
                        OECP_ERR_CAPACITY,
                        f"payload ({aligned_len} aligned bytes) exceeds remaining cxl_shm arena "
                        f"({self.data_capacity - cursor} bytes)",
                    )

                data_pos = self.data_offset + cursor
                if plen > 0:
                    mm[data_pos : data_pos + plen] = data
                pad = aligned_len - plen
                if pad > 0:
                    mm[data_pos + plen : data_pos + aligned_len] = b"\x00" * pad
                pcrc = zlib.crc32(data) & 0xFFFFFFFF

                # Visibility barrier step 1: flush tensor payload before directory metadata.
                self._visibility_flush(data_pos, aligned_len)

                new_epoch = epoch + 1
                flags = CXL_SLOT_VALID | CXL_SLOT_SEALED
                slot_body = struct.pack(
                    "<QQQQQIIII",
                    slot_id,
                    prefix_hash_lo & 0xFFFFFFFFFFFFFFFF,
                    data_pos,
                    plen,
                    new_epoch,
                    pcrc,
                    flags,
                    layer_index & 0xFFFFFFFF,
                    token_count & 0xFFFFFFFF,
                )
                ecrc = zlib.crc32(slot_body) & 0xFFFFFFFF
                slot_off = self.dir_offset + free_idx * CXL_SLOT_BYTES
                mm[slot_off : slot_off + CXL_SLOT_BYTES] = slot_body + struct.pack("<II", ecrc, 0)

                # Visibility barrier step 2: flush directory entry before publishing epoch.
                self._visibility_flush(slot_off, CXL_SLOT_BYTES)

                last_read_ep, flush_count, inval_count = self._read_hdr2(mm)
                self._write_hdr2(mm, last_read_ep, flush_count + 1, inval_count)
                next_owner = owner_id if had_lease else 0
                self._write_hdr1(mm, new_epoch, next_owner, lease_seq, cursor + aligned_len, active + 1)
                self._visibility_flush(0, CXL_PAGE_BYTES)
            except BaseException:
                if not had_lease:
                    # Restore unlocked state if publish failed before commit.
                    self._write_hdr1(mm, epoch, 0, lease_seq, cursor, active)
                raise

            return CxlSlotInfo(
                slot_id=slot_id,
                prefix_hash_lo=prefix_hash_lo & 0xFFFFFFFFFFFFFFFF,
                data_offset=data_pos,
                payload_len=plen,
                epoch=new_epoch,
                payload_crc32=pcrc,
                state_flags=flags,
                layer_index=layer_index & 0xFFFFFFFF,
                token_count=token_count & 0xFFFFFFFF,
            )

    def _parse_and_verify_slot(self, mm: mmap.mmap, slot_off: int) -> tuple[CxlSlotInfo, memoryview]:
        raw = mm[slot_off : slot_off + CXL_SLOT_BYTES]
        (
            slot_id,
            prefix_hash_lo,
            data_off,
            plen,
            epoch,
            stored_pcrc,
            flags,
            layer_index,
            token_count,
            stored_ecrc,
            _reserved,
        ) = _SLOT_STRUCT.unpack(raw)
        calc_ecrc = zlib.crc32(raw[:_SLOT_CRC_COVER]) & 0xFFFFFFFF
        if calc_ecrc != stored_ecrc:
            raise OecpError(OECP_ERR_INTEGRITY, f"cxl_shm slot {slot_id} directory CRC-32 mismatch")
        if (flags & CXL_SLOT_VALID) == 0:
            raise OecpError(OECP_ERR_INTEGRITY, f"cxl_shm slot {slot_id} is not marked VALID")
        if data_off < self.data_offset or (data_off % CXL_CACHE_LINE) != 0:
            raise OecpError(OECP_ERR_INTEGRITY, f"cxl_shm slot {slot_id} has invalid/unaligned offset {data_off}")
        if data_off > self.region_size or plen > self.region_size - data_off:
            raise OecpError(OECP_ERR_INTEGRITY, f"cxl_shm slot {slot_id} payload exceeds region bounds")
        view = memoryview(mm)[data_off : data_off + plen]
        calc_pcrc = zlib.crc32(view) & 0xFFFFFFFF
        if calc_pcrc != stored_pcrc:
            view.release()
            raise OecpError(OECP_ERR_INTEGRITY, f"cxl_shm slot {slot_id} payload CRC-32 mismatch")
        info = CxlSlotInfo(
            slot_id=slot_id,
            prefix_hash_lo=prefix_hash_lo,
            data_offset=data_off,
            payload_len=plen,
            epoch=epoch,
            payload_crc32=stored_pcrc,
            state_flags=flags,
            layer_index=layer_index,
            token_count=token_count,
        )
        return info, view

    def read_view(self, slot_id: int) -> tuple[CxlSlotInfo, memoryview]:
        """Return a zero-copy ``(CxlSlotInfo, memoryview)`` into the mapped region.

        Caller MUST release the returned ``memoryview`` before closing the region.
        """
        if slot_id <= 0:
            raise OecpError(OECP_ERR_INVALID_ARG, "slot_id must be a positive integer")
        with self._local_lock:
            mm = self._require_open()
            self._visibility_flush(0, CXL_PAGE_BYTES)
            for i in range(self.max_slots):
                slot_off = self.dir_offset + i * CXL_SLOT_BYTES
                (cur_id,) = struct.unpack_from("<Q", mm, slot_off)
                if cur_id != slot_id:
                    continue
                info, view = self._parse_and_verify_slot(mm, slot_off)
                epoch, _, _, _, _ = self._read_hdr1(mm)
                _, flush_count, inval_count = self._read_hdr2(mm)
                self._write_hdr2(mm, epoch, flush_count, inval_count + 1)
                return info, view
            raise OecpError(OECP_ERR_INVALID_ARG, f"unknown cxl_shm slot_id: {slot_id}")

    def read_bytes(self, slot_id: int) -> tuple[CxlSlotInfo, bytes]:
        """Convenience copy read that releases the underlying memoryview immediately."""
        info, view = self.read_view(slot_id)
        try:
            return info, view.tobytes()
        finally:
            view.release()

    def list_slots(self) -> list[CxlSlotInfo]:
        """List all valid published slots in directory order."""
        with self._local_lock:
            mm = self._require_open()
            self._visibility_flush(0, CXL_PAGE_BYTES)
            slots: list[CxlSlotInfo] = []
            for i in range(self.max_slots):
                slot_off = self.dir_offset + i * CXL_SLOT_BYTES
                (cur_id,) = struct.unpack_from("<Q", mm, slot_off)
                if cur_id == 0:
                    continue
                info, view = self._parse_and_verify_slot(mm, slot_off)
                view.release()
                slots.append(info)
            return slots

    def reset(self, *, owner_id: int = 1) -> None:
        """Clear all directory slots and zero the data arena (no cross-request state leakage)."""
        if owner_id <= 0:
            raise OecpError(OECP_ERR_INVALID_ARG, "owner_id must be positive")
        with self._local_lock, self._fabric_flock():
            mm = self._require_open()
            epoch, cur_owner, lease_seq, _cursor, _active = self._read_hdr1(mm)
            if cur_owner not in (0, owner_id):
                raise OecpError(OECP_ERR_BUSY, f"fabric lease held by owner {cur_owner}")
            dir_bytes = self.max_slots * CXL_SLOT_BYTES
            mm[self.dir_offset : self.dir_offset + dir_bytes] = b"\x00" * dir_bytes
            mm[self.data_offset : self.data_offset + self.data_capacity] = b"\x00" * self.data_capacity
            self._write_hdr1(mm, epoch + 1, cur_owner, lease_seq, 0, 0)
            self._visibility_flush(0, self.region_size)

    def close(self) -> None:
        with self._local_lock:
            if self._mm is not None:
                self._mm.close()
                self._mm = None
            if self._fd >= 0:
                os.close(self._fd)
                self._fd = -1

    def __enter__(self) -> CxlShmRegion:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
