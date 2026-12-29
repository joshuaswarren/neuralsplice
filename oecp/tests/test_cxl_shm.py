"""Round-trip, alignment, lease, visibility-barrier, and negative-control tests for `cxl_shm`."""

from __future__ import annotations

import mmap
import os
import stat
import struct
from pathlib import Path

import pytest

from oecp import discover
from oecp.cxl_shm import (
    CXL_CACHE_LINE,
    CXL_PAGE_BYTES,
    CXL_SHM_MODE,
    CXL_SLOT_SEALED,
    CXL_SLOT_VALID,
    CxlShmRegion,
    is_cxl_shm_available,
)
from oecp.errors import (
    OECP_ERR_BUSY,
    OECP_ERR_CAPACITY,
    OECP_ERR_INTEGRITY,
    OECP_ERR_INVALID_ARG,
    OECP_ERR_STATE_FORMAT,
    OecpError,
)

pytestmark = pytest.mark.skipif(not is_cxl_shm_available(), reason="POSIX cxl_shm unavailable")


def test_publish_on_16k_host_keeps_4k_wire_layout(tmp_path, monkeypatch):
    flushed = []

    class HostMapping(mmap.mmap):
        def flush(self, offset=0, size=0):
            assert offset % 16384 == 0
            flushed.append((offset, size))

    monkeypatch.setattr(mmap, "mmap", HostMapping)
    monkeypatch.setattr(mmap, "PAGESIZE", 16384)
    with CxlShmRegion.create(tmp_path / "pool", data_capacity=20480) as region:
        slot = region.publish(1, bytes(16384), owner_id=1)
        assert slot.data_offset == 4096
        region.publish(2, b"payload", owner_id=1)
        assert (16384, 4096 + CXL_CACHE_LINE) in flushed


def test_cxl_shm_roundtrip_0600_alignment_and_zero_copy_view(tmp_path: Path):
    shm_path = tmp_path / "pool.cxlshm"
    old_umask = os.umask(0o000)
    try:
        writer = CxlShmRegion.create(shm_path, data_capacity=8192, max_slots=8)
    finally:
        os.umask(old_umask)

    try:
        st = os.lstat(shm_path)
        assert stat.S_ISREG(st.st_mode)
        assert stat.S_IMODE(st.st_mode) == CXL_SHM_MODE == 0o600

        p1 = b"layer-0-kv-payload-" + bytes(range(64))
        p2 = b"layer-1-gdn-state-" + b"\xaa" * 131
        s1 = writer.publish(10, p1, owner_id=1, prefix_hash_lo=0xAABBCCDD11223344, layer_index=0, token_count=64)
        s2 = writer.publish(20, p2, owner_id=1, prefix_hash_lo=0x5566778899AABBCC, layer_index=1, token_count=64)

        # Pointer-free base-relative offsets are strictly 64-byte cache-line aligned.
        assert s1.data_offset >= CXL_PAGE_BYTES
        assert s1.data_offset % CXL_CACHE_LINE == 0
        assert s2.data_offset > s1.data_offset
        assert s2.data_offset % CXL_CACHE_LINE == 0
        assert s1.state_flags == (CXL_SLOT_VALID | CXL_SLOT_SEALED)

        with CxlShmRegion.open(shm_path, require_private_mode=True) as reader:
            hdr = reader.header()
            assert hdr.version == 1
            assert hdr.cache_line_bytes == CXL_CACHE_LINE
            assert hdr.dir_offset % CXL_CACHE_LINE == 0
            assert hdr.data_offset % CXL_PAGE_BYTES == 0
            assert hdr.active_slots == 2
            assert hdr.publish_epoch == 2
            assert hdr.flush_count >= 2

            info1, view1 = reader.read_view(10)
            try:
                assert info1 == s1
                assert view1.tobytes() == p1
            finally:
                view1.release()

            info2, data2 = reader.read_bytes(20)
            assert info2 == s2
            assert data2 == p2

            assert [s.slot_id for s in reader.list_slots()] == [10, 20]
            assert reader.header().invalidate_count >= 2
    finally:
        writer.close()


def test_cxl_shm_lease_contention_capacity_and_reset_zero_leak(tmp_path: Path):
    shm_path = tmp_path / "lease.cxlshm"
    with (
        CxlShmRegion.create(shm_path, data_capacity=4096, max_slots=2) as peer_a,
        CxlShmRegion.open(shm_path) as peer_b,
    ):
        # Two-tiered fabric lease contention -> OECP_ERR_BUSY
        peer_a.acquire_lease(101)
        with pytest.raises(OecpError) as exc:
            peer_b.acquire_lease(202)
        assert exc.value.code is OECP_ERR_BUSY
        with pytest.raises(OecpError) as exc:
            peer_b.publish(1, b"blocked", owner_id=202)
        assert exc.value.code is OECP_ERR_BUSY
        with pytest.raises(OecpError) as exc:
            peer_b.release_lease(202)
        assert exc.value.code is OECP_ERR_BUSY

        # Owner can publish while holding lease, then release
        peer_a.publish(1, b"secret-prompt-kv", owner_id=101)
        peer_a.release_lease(101)

        # Duplicate slot_id -> OECP_ERR_BUSY
        with pytest.raises(OecpError) as exc:
            peer_b.publish(1, b"dup", owner_id=202)
        assert exc.value.code is OECP_ERR_BUSY

        # Second slot fills the 2-slot directory
        peer_b.publish(2, b"second-slot", owner_id=202)
        with pytest.raises(OecpError) as exc:
            peer_b.publish(3, b"no-more-slots", owner_id=202)
        assert exc.value.code is OECP_ERR_CAPACITY

        # Reset wipes directory AND zeroes backing arena bytes (no cross-request leakage).
        peer_a.reset(owner_id=101)
        assert peer_b.list_slots() == []
        with pytest.raises(OecpError) as exc:
            peer_b.read_bytes(1)
        assert exc.value.code is OECP_ERR_INVALID_ARG
        raw_bytes = shm_path.read_bytes()
        assert b"secret-prompt-kv" not in raw_bytes

        # Arena payload overflow -> OECP_ERR_CAPACITY
        with pytest.raises(OecpError) as exc:
            peer_a.publish(9, b"X" * 5000, owner_id=101)
        assert exc.value.code is OECP_ERR_CAPACITY


def test_cxl_shm_negative_controls_corruption_version_truncation_permissions(tmp_path: Path):
    shm_path = tmp_path / "corrupt.cxlshm"
    with CxlShmRegion.create(shm_path, data_capacity=4096, max_slots=4) as reg:
        slot = reg.publish(1, b"integrity-checked-bytes", owner_id=1)

    # Non-0600 permissions rejected on open
    os.chmod(shm_path, 0o644)
    with pytest.raises(OecpError) as exc:
        CxlShmRegion.open(shm_path, require_private_mode=True)
    assert exc.value.code is OECP_ERR_INTEGRITY
    os.chmod(shm_path, 0o600)

    # Symlink rejected
    link = tmp_path / "sym.cxlshm"
    link.symlink_to(shm_path)
    with pytest.raises(OecpError) as exc:
        CxlShmRegion.open(link)
    assert exc.value.code is OECP_ERR_INVALID_ARG

    # Flip 1 bit in payload -> OECP_ERR_INTEGRITY
    with open(shm_path, "r+b") as f:
        f.seek(slot.data_offset)
        orig = f.read(1)
        f.seek(slot.data_offset)
        f.write(bytes([orig[0] ^ 0xFF]))
    with CxlShmRegion.open(shm_path) as reg, pytest.raises(OecpError) as exc:
        reg.read_bytes(1)
    assert exc.value.code is OECP_ERR_INTEGRITY

    # Restore payload, then corrupt directory entry -> OECP_ERR_INTEGRITY
    with open(shm_path, "r+b") as f:
        f.seek(slot.data_offset)
        f.write(orig)
        f.seek(256 + 48)  # layer_index inside slot 0
        f.write(struct.pack("<I", 999))
    with CxlShmRegion.open(shm_path) as reg, pytest.raises(OecpError) as exc:
        reg.read_bytes(1)
    assert exc.value.code is OECP_ERR_INTEGRITY

    # Bad version -> OECP_ERR_STATE_FORMAT
    ver_path = tmp_path / "badver.cxlshm"
    with CxlShmRegion.create(ver_path, data_capacity=4096, max_slots=4):
        pass
    with open(ver_path, "r+b") as f:
        f.seek(4)
        f.write(struct.pack("<I", 2))
    with pytest.raises(OecpError) as exc:
        CxlShmRegion.open(ver_path)
    assert exc.value.code is OECP_ERR_STATE_FORMAT

    # Bad cache line size -> OECP_ERR_STATE_FORMAT
    cl_path = tmp_path / "badcl.cxlshm"
    with CxlShmRegion.create(cl_path, data_capacity=4096, max_slots=4):
        pass
    with open(cl_path, "r+b") as f:
        f.seek(8)
        f.write(struct.pack("<I", 128))
    with pytest.raises(OecpError) as exc:
        CxlShmRegion.open(cl_path)
    assert exc.value.code is OECP_ERR_STATE_FORMAT

    # Bad header CRC -> OECP_ERR_INTEGRITY
    crc_path = tmp_path / "badcrc.cxlshm"
    with CxlShmRegion.create(crc_path, data_capacity=4096, max_slots=4):
        pass
    with open(crc_path, "r+b") as f:
        f.seek(48)
        f.write(b"\x00\x00\x00\x00")
    with pytest.raises(OecpError) as exc:
        CxlShmRegion.open(crc_path)
    assert exc.value.code is OECP_ERR_INTEGRITY

    # Bad magic -> OECP_ERR_INTEGRITY
    mag_path = tmp_path / "badmagic.cxlshm"
    with CxlShmRegion.create(mag_path, data_capacity=4096, max_slots=4):
        pass
    with open(mag_path, "r+b") as f:
        f.seek(0)
        f.write(b"NOPE")
    with pytest.raises(OecpError) as exc:
        CxlShmRegion.open(mag_path)
    assert exc.value.code is OECP_ERR_INTEGRITY

    # Crafted dir_offset wraparound (2^64 - 2048, max_slots = 32) with valid CRC-32 -> OECP_ERR_INTEGRITY
    import zlib

    wrap_path = tmp_path / "wrap.cxlshm"
    with CxlShmRegion.create(wrap_path, data_capacity=4096, max_slots=32):
        pass
    wrap_prefix = struct.pack("<4sIIIQQQQ", b"OCXL", 1, 64, 32, 8192, (1 << 64) - 2048, 4096, 4096)
    wrap_crc = zlib.crc32(wrap_prefix) & 0xFFFFFFFF
    with open(wrap_path, "r+b") as f:
        f.seek(0)
        f.write(wrap_prefix + struct.pack("<I", wrap_crc))
    with pytest.raises(OecpError) as exc:
        CxlShmRegion.open(wrap_path)
    assert exc.value.code is OECP_ERR_INTEGRITY

    # Truncated file -> OECP_ERR_INTEGRITY
    trunc_path = tmp_path / "trunc.cxlshm"
    with CxlShmRegion.create(trunc_path, data_capacity=4096, max_slots=4):
        pass
    os.truncate(trunc_path, 512)
    with pytest.raises(OecpError) as exc:
        CxlShmRegion.open(trunc_path)
    assert exc.value.code is OECP_ERR_INTEGRITY


def test_discover_advertises_cxl_shm_bulk_state(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(discover, "http_get", lambda *_a, **_kw: {"data": [{"id": "m"}]})
    monkeypatch.setattr(discover, "probe_tokenize", lambda *_: None)
    monkeypatch.setattr(discover, "_gpu_summary", dict)

    shm_path = tmp_path / "adv.cxlshm"
    caps = discover.build_capabilities(
        "http://127.0.0.1:1",
        "fake",
        declared={"cxl_shm_path": str(shm_path)},
    )
    assert "cxl_shm" in caps["transports"]["bulk_state"]
    assert caps["transports"]["cxl_shm"] == {
        "supported": True,
        "version": 1,
        "path": str(shm_path),
        "mode": "0600",
    }


def test_cxl_shm_visibility_flush_aligns_to_16k_host_pages(tmp_path: Path, monkeypatch):
    """On 16 KiB page hosts (Apple Silicon Linux/macOS), data_offset=4096 is
    not host-page-aligned; msync/mmap.flush must align down to mmap.PAGESIZE
    to avoid EINVAL."""
    import mmap as std_mmap

    import oecp.cxl_shm as cxl_mod

    flushes: list[tuple[int, int]] = []

    class _SpyMmap(std_mmap.mmap):
        def flush(self, offset: int = 0, size: int = 0) -> None:
            assert offset % 16384 == 0, f"unaligned flush offset {offset} for 16 KiB pages"
            flushes.append((offset, size))
            return super().flush(offset, size)

    monkeypatch.setattr(cxl_mod.mmap, "PAGESIZE", 16384)
    monkeypatch.setattr(cxl_mod.mmap, "mmap", _SpyMmap)
    shm_path = tmp_path / "page16k.cxlshm"

    with CxlShmRegion.create(shm_path, data_capacity=32768, max_slots=8) as reg:
        assert reg.data_offset == CXL_PAGE_BYTES == 4096
        reg.publish(1, b"x" * 256, owner_id=1)
        reg.publish(2, b"y" * 256, owner_id=1)
        reg.header()
        # Offset 20480 (16384 + 4096) must flush starting at 16384, not 20480.
        reg._visibility_flush(20480, 128)
    assert any(off == 0 for off, _ in flushes)
    assert any(off == 16384 for off, _ in flushes)
    assert all(off % 16384 == 0 for off, _ in flushes)
