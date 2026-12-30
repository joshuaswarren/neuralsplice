"""C99 <-> Zig <-> Python cxl_shm end-to-end round-trip parity.

One shared OECP-1 cxl_shm region file is written and read by all three
transport bindings against the identical binary layout:

  - C99:    oecp/c/oecp-shm-cli       (oecp_shm.h, the reference implementation)
  - Zig:    splice-core oecp-shm-tool (oecp_shm_bridge externs over the C ABI)
  - Python: oecp.cxl_shm.CxlShmRegion

The test lives in the oecp lane because the lane-boundary gate forbids
layer-splice Python code from importing the oecp package; the sibling
tool binaries are driven through subprocess, which crosses lanes freely.

Every leg asserts the same slot tuple (id, prefix_hash_lo, data_offset,
payload_len, epoch, payload_crc32, state_flags, layer_index, token_count),
the same payload bytes, and the same header counters — plus the fabric-lease
BUSY exclusion and the CRC-integrity refusal shared by all three readers.
"""

from __future__ import annotations

import json
import mmap
import os
import shutil
import subprocess
import zlib
from pathlib import Path

import pytest

from oecp.cxl_shm import CxlShmRegion, is_cxl_shm_available
from oecp.errors import OecpError

REPO_ROOT = Path(__file__).resolve().parents[2]
OECP_C_DIR = REPO_ROOT / "oecp" / "c"
SPLICE_CORE_DIR = REPO_ROOT / "layer-splice" / "native" / "splice-core"
OECP_SHM_CLI = OECP_C_DIR / "oecp-shm-cli"
OECP_SHM_TOOL = SPLICE_CORE_DIR / "zig-out" / "bin" / "oecp-shm-tool"


def _find_zig() -> Path | None:
    for cand in (
        shutil.which("zig"),
        Path.home() / ".local" / "bin" / "zig",
        Path.home() / ".local" / "zig-0.17.1" / "zig",
        Path.home() / ".local" / "opt" / "zig-x86_64-linux-0.17.1" / "zig",
    ):
        if cand is not None:
            p = Path(cand)
            if p.is_file() and os.access(p, os.X_OK):
                return p
    return None


def _ensure_zig_tool() -> Path:
    if not OECP_SHM_TOOL.is_file():
        zig = _find_zig()
        if zig is None or not (SPLICE_CORE_DIR / "build.zig").is_file():
            pytest.skip("oecp-shm-tool binary and zig 0.17.1 unavailable on host")
        res = subprocess.run(
            [str(zig), "build", "-Doptimize=ReleaseFast"],
            cwd=SPLICE_CORE_DIR,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0 or not OECP_SHM_TOOL.is_file():
            pytest.skip("oecp-shm-tool build failed on this host")
    return OECP_SHM_TOOL


def _ensure_c_cli() -> Path:
    if not OECP_SHM_CLI.is_file():
        res = subprocess.run(
            ["make", "-C", str(OECP_C_DIR), "oecp-shm-cli"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0 or not OECP_SHM_CLI.is_file():
            pytest.skip("oecp-shm-cli build failed on this host")
    return OECP_SHM_CLI


def _run(tool: Path, *args: str) -> dict:
    res = subprocess.run([str(tool), *args], capture_output=True, text=True, check=False)
    return {"rc": res.returncode, "out": json.loads(res.stdout.strip()), "stderr": res.stderr}


def _run_ok(tool: Path, *args: str) -> dict:
    r = _run(tool, *args)
    assert r["rc"] == 0 and r["out"]["ok"] is True, (args, r)
    return r["out"]


@pytest.fixture()
def tools() -> tuple[Path, Path]:
    if not is_cxl_shm_available():
        pytest.skip("cxl_shm requires a POSIX host with mmap/fcntl")
    return _ensure_c_cli(), _ensure_zig_tool()


def _expect_slot(slot: dict | object, *, slot_id: int, ph: int, plen: int, epoch: int,
                 layer: int, toks: int, payload: bytes) -> None:
    get = (lambda k: slot[k]) if isinstance(slot, dict) else (lambda k: getattr(slot, k))
    assert get("slot_id") == slot_id
    assert get("prefix_hash_lo") == ph
    assert get("payload_len") == plen
    assert get("epoch") == epoch
    assert get("payload_crc32") == (zlib.crc32(payload) & 0xFFFFFFFF)
    assert get("state_flags") == 0b11  # CXL_SLOT_VALID | CXL_SLOT_SEALED
    assert get("layer_index") == layer
    assert get("token_count") == toks


def test_three_language_round_trip_parity(tmp_path: Path, tools: tuple[Path, Path]) -> None:
    c_cli, zig_tool = tools
    shm = tmp_path / "parity.shm"

    # Python creates the region; each language then publishes one slot in turn.
    py = CxlShmRegion.create(shm, 8192, max_slots=8)
    try:
        c_payload = b"c99-slot-payload-A"
        d = _run_ok(c_cli, "publish", str(shm), "7", "11", c_payload.hex(), "0xC99C99", "1", "11")
        assert d["epoch"] == 1
        _expect_slot(d, slot_id=11, ph=0xC99C99, plen=len(c_payload), epoch=1,
                     layer=1, toks=11, payload=c_payload)

        z_payload = b"zig-slot-payload-B"
        d = _run_ok(zig_tool, "publish", str(shm), "8", "22", z_payload.hex(), "0x216921", "2", "22")
        assert d["epoch"] == 2
        _expect_slot(d, slot_id=22, ph=0x216921, plen=len(z_payload), epoch=2,
                     layer=2, toks=22, payload=z_payload)

        p_payload = b"py-slot-payload-C"
        ps = py.publish(33, p_payload, owner_id=9, prefix_hash_lo=0xB0E9, layer_index=3, token_count=33)
        assert ps.epoch == 3
        _expect_slot(ps, slot_id=33, ph=0xB0E9, plen=len(p_payload), epoch=3,
                     layer=3, toks=33, payload=p_payload)

        expected = {
            11: (c_payload, 0xC99C99, 1, 1, 11),
            22: (z_payload, 0x216921, 2, 2, 22),
            33: (p_payload, 0xB0E9, 3, 3, 33),
        }

        # Every reader verifies every slot: same metadata and identical bytes.
        for slot_id, (payload, ph, epoch, layer, toks) in expected.items():
            d = _run_ok(c_cli, "read", str(shm), str(slot_id))
            _expect_slot(d, slot_id=slot_id, ph=ph, plen=len(payload), epoch=epoch,
                         layer=layer, toks=toks, payload=payload)
            assert bytes.fromhex(d["payload_hex"]) == payload

            d = _run_ok(zig_tool, "read", str(shm), str(slot_id))
            _expect_slot(d, slot_id=slot_id, ph=ph, plen=len(payload), epoch=epoch,
                         layer=layer, toks=toks, payload=payload)
            assert bytes.fromhex(d["payload_hex"]) == payload

            info, body = py.read_bytes(slot_id)
            _expect_slot(info, slot_id=slot_id, ph=ph, plen=len(payload), epoch=epoch,
                         layer=layer, toks=toks, payload=payload)
            assert body == payload

        # Header counters agree across all three readers.
        cursor = sum(max(64, -(-len(p) // 64) * 64) for p, *_ in expected.values())
        for hdr in (
            _run_ok(c_cli, "header", str(shm)),
            _run_ok(zig_tool, "header", str(shm)),
            vars(py.header()),
        ):
            assert hdr["publish_epoch"] == 3
            assert hdr["active_slots"] == 3
            assert hdr["write_cursor"] == cursor
            assert hdr["data_capacity"] == 8192
            assert hdr["max_slots"] == 8
    finally:
        py.close()


def test_fabric_lease_excludes_foreign_owner_across_languages(
    tmp_path: Path, tools: tuple[Path, Path]
) -> None:
    c_cli, zig_tool = tools
    shm = tmp_path / "lease.shm"

    py = CxlShmRegion.create(shm, 4096, max_slots=4)
    try:
        # C acquires the fabric lease; Zig is then refused, Python is refused.
        _run_ok(c_cli, "lease", str(shm), "acquire", "77")
        busy_z = _run(zig_tool, "publish", str(shm), "8", "5", b"x".hex())
        assert busy_z["rc"] == 1 and busy_z["out"]["ok"] is False
        assert busy_z["out"]["error"] == "Busy"
        with pytest.raises(OecpError, match="OECP_ERR_BUSY"):
            py.publish(5, b"x", owner_id=9)
        busy_c = _run(c_cli, "publish", str(shm), "9", "5", b"x".hex())
        assert busy_c["rc"] == 1 and busy_c["out"]["ok"] is False
        assert busy_c["out"]["error"] == "Busy"

        # Owner publishes under its own lease, then releases; everyone can write again.
        _run_ok(c_cli, "publish", str(shm), "77", "5", b"owned".hex())
        _run_ok(c_cli, "lease", str(shm), "release", "77")
        d = _run_ok(zig_tool, "publish", str(shm), "8", "6", b"free".hex())
        assert d["epoch"] == 2
        assert py.header().active_slots == 2
    finally:
        py.close()


def test_crc_integrity_refusal_is_identical_across_languages(
    tmp_path: Path, tools: tuple[Path, Path]
) -> None:
    c_cli, zig_tool = tools
    shm = tmp_path / "torn.shm"

    py = CxlShmRegion.create(shm, 4096, max_slots=4)
    payload = b"integrity-checked-payload"
    info = py.publish(7, payload, owner_id=1)
    py.close()

    # Corrupt one payload byte in place (Python's own mmap sees the same file).
    fd = os.open(shm, os.O_RDWR)
    mm = mmap.mmap(fd, 0, access=mmap.ACCESS_WRITE)
    mm[info.data_offset] ^= 0xFF
    mm.flush()
    mm.close()
    os.close(fd)

    py2 = CxlShmRegion.open(shm)
    try:
        with pytest.raises(OecpError, match="OECP_ERR_INTEGRITY"):
            py2.read_view(7)
    finally:
        py2.close()
    for tool in (c_cli, zig_tool):
        r = _run(tool, "read", str(shm), "7")
        assert r["rc"] == 1 and r["out"]["ok"] is False
        assert r["out"]["error"] == "Integrity"


def test_reset_reclaims_arena_for_all_languages(tmp_path: Path, tools: tuple[Path, Path]) -> None:
    c_cli, zig_tool = tools
    shm = tmp_path / "reset.shm"

    _run_ok(c_cli, "create", str(shm), "4096", "4")
    _run_ok(zig_tool, "publish", str(shm), "8", "1", b"aa".hex())
    _run_ok(zig_tool, "publish", str(shm), "8", "2", b"bb".hex())

    py = CxlShmRegion.open(shm)
    try:
        assert py.header().active_slots == 2
    finally:
        py.close()

    _run_ok(c_cli, "reset", str(shm), "1")
    for hdr in (
        _run_ok(zig_tool, "header", str(shm)),
        vars(CxlShmRegion.open(shm).header()),
    ):
        assert hdr["active_slots"] == 0
        assert hdr["write_cursor"] == 0

    # And the region is writable again by any language afterwards.
    d = _run_ok(zig_tool, "publish", str(shm), "8", "3", b"cc".hex())
    assert d["epoch"] >= 1
