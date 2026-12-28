"""C99 ABI compilation, execution, and Python<->C99 wire/SHM interop tests."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from oecp.cxl_shm import CXL_MAGIC, CxlShmRegion, is_cxl_shm_available
from oecp.errors import ALL_STATUS_CODES, OECP_ERR_INTEGRITY, OECP_OK, OecpError
from oecp.uds_bin import UDS_HEADER_SIZE, UDS_MAGIC, UdsOpcode, encode_header

CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
C_DIR = Path(__file__).resolve().parents[1] / "c"

pytestmark = pytest.mark.skipif(CC is None, reason="no C99 compiler found")


class _UdsHeaderC(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint16),
        ("opcode", ctypes.c_uint16),
        ("req_id", ctypes.c_uint64),
        ("status_or_flags", ctypes.c_uint32),
        ("payload_len", ctypes.c_uint32),
    ]


class _CxlSlotInfoC(ctypes.Structure):
    _fields_ = [
        ("slot_id", ctypes.c_uint64),
        ("prefix_hash_lo", ctypes.c_uint64),
        ("data_offset", ctypes.c_uint64),
        ("payload_len", ctypes.c_uint64),
        ("epoch", ctypes.c_uint64),
        ("payload_crc32", ctypes.c_uint32),
        ("state_flags", ctypes.c_uint32),
        ("layer_index", ctypes.c_uint32),
        ("token_count", ctypes.c_uint32),
    ]


def test_c99_abi_suite_builds_with_strict_werror_and_passes(tmp_path: Path):
    assert CC is not None
    oecp_o = tmp_path / "oecp.o"
    shm_o = tmp_path / "oecp_shm.o"
    test_bin = tmp_path / "test_oecp"

    # Pure ISO C99 compilation for oecp.c (no POSIX extensions required)
    subprocess.run(
        [
            CC,
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-c",
            str(C_DIR / "oecp.c"),
            "-o",
            str(oecp_o),
        ],
        check=True,
    )
    subprocess.run(
        [
            CC,
            "-std=c99",
            "-D_POSIX_C_SOURCE=200809L",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-c",
            str(C_DIR / "oecp_shm.c"),
            "-o",
            str(shm_o),
        ],
        check=True,
    )
    subprocess.run(
        [
            CC,
            "-std=c99",
            "-D_POSIX_C_SOURCE=200809L",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            str(C_DIR / "test_oecp.c"),
            str(oecp_o),
            str(shm_o),
            "-o",
            str(test_bin),
        ],
        check=True,
    )
    out = subprocess.run([str(test_bin)], check=True, capture_output=True, text=True).stdout
    assert "ALL PASSED" in out


def test_c99_abi_suite_passes_under_asan_ubsan(tmp_path: Path):
    assert CC is not None
    asan_bin = tmp_path / "test_oecp_asan"
    compile_res = subprocess.run(
        [
            CC,
            "-std=c99",
            "-D_POSIX_C_SOURCE=200809L",
            "-O1",
            "-g",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            str(C_DIR / "test_oecp.c"),
            str(C_DIR / "oecp.c"),
            str(C_DIR / "oecp_shm.c"),
            "-o",
            str(asan_bin),
        ],
        capture_output=True,
        text=True,
    )
    if compile_res.returncode != 0 and ("libasan" in compile_res.stderr or "sanitize" in compile_res.stderr):
        pytest.skip(f"ASan/UBSan runtime unavailable on host toolchain: {compile_res.stderr.strip()}")
    assert compile_res.returncode == 0, compile_res.stderr
    cmd = [str(asan_bin)]
    if sys.platform.startswith("linux") and shutil.which("setarch"):
        # Disable high-entropy ASLR (vm.mmap_rnd_bits=32) for GCC libasan compatibility.
        cmd = ["setarch", platform.machine(), "-R", *cmd]
    env = dict(os.environ, UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1")
    run_res = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=15, env=env)
    assert "ALL PASSED" in run_res.stdout


def test_c99_python_wire_and_cxl_shm_bit_interop(tmp_path: Path):
    assert CC is not None
    lib_path = tmp_path / "liboecp.so"
    subprocess.run(
        [
            CC,
            "-std=c99",
            "-D_POSIX_C_SOURCE=200809L",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-fPIC",
            "-shared",
            str(C_DIR / "oecp.c"),
            str(C_DIR / "oecp_shm.c"),
            "-o",
            str(lib_path),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(lib_path))

    # 1. All 12 status names match Python OecpStatus verbatim
    lib.oecp_status_name.argtypes = [ctypes.c_int]
    lib.oecp_status_name.restype = ctypes.c_char_p
    for status in ALL_STATUS_CODES:
        assert lib.oecp_status_name(int(status)).decode("ascii") == status.name

    # 2. UDS 24-byte wire header matches Python encode_header bit-for-bit
    lib.oecp_uds_header_encode.argtypes = [ctypes.POINTER(_UdsHeaderC), ctypes.c_char_p]
    lib.oecp_uds_header_encode.restype = ctypes.c_int
    hdr_c = _UdsHeaderC(
        magic=int.from_bytes(UDS_MAGIC, "little"),
        version=1,
        opcode=int(UdsOpcode.OP_MANAGED_ROUND),
        req_id=0x0123456789ABCDEF,
        status_or_flags=0x07,
        payload_len=256,
    )
    c_wire = ctypes.create_string_buffer(UDS_HEADER_SIZE)
    assert lib.oecp_uds_header_encode(ctypes.byref(hdr_c), c_wire) == int(OECP_OK)
    py_wire = encode_header(UdsOpcode.OP_MANAGED_ROUND, 0x0123456789ABCDEF, 0x07, 256)
    assert c_wire.raw == py_wire

    # 3. CRC-32 matches Python zlib.crc32
    lib.oecp_crc32.argtypes = [ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t]
    lib.oecp_crc32.restype = ctypes.c_uint32
    for byte in range(256):
        sample = bytes([byte])
        assert lib.oecp_crc32(0, sample, 1) == zlib.crc32(sample)
    seed = 0x89ABCDEF
    assert lib.oecp_crc32(seed, None, 0) == seed
    assert lib.oecp_crc32(seed, None, 1) == seed
    payload = bytes(range(256)) * 4096
    crc = lib.oecp_crc32(seed, payload, 57)
    assert lib.oecp_crc32(crc, payload[57:], len(payload) - 57) == zlib.crc32(payload, seed)

    # 4. Bidirectional C99 <-> Python cxl_shm zero-copy interop
    if not is_cxl_shm_available():
        return
    shm_path = tmp_path / "interop.cxlshm"
    lib.oecp_cxl_shm_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_bool,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.oecp_cxl_shm_create.restype = ctypes.c_int
    lib.oecp_cxl_shm_publish.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_CxlSlotInfoC),
    ]
    lib.oecp_cxl_shm_publish.restype = ctypes.c_int
    lib.oecp_cxl_shm_read_view.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(_CxlSlotInfoC),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
    ]
    lib.oecp_cxl_shm_read_view.restype = ctypes.c_int
    lib.oecp_cxl_shm_close.argtypes = [ctypes.c_void_p]
    lib.oecp_cxl_shm_close.restype = None

    c_reg = ctypes.c_void_p()
    assert lib.oecp_cxl_shm_create(str(shm_path).encode(), 8192, 8, True, ctypes.byref(c_reg)) == int(OECP_OK)
    try:
        c_payload = b"written-by-C99-read-by-Python-zero-copy"
        c_slot = _CxlSlotInfoC()
        assert (
            lib.oecp_cxl_shm_publish(
                c_reg,
                1,
                100,
                0xDEADBEEF01020304,
                7,
                512,
                c_payload,
                len(c_payload),
                ctypes.byref(c_slot),
            )
            == int(OECP_OK)
        )

        # Python opens the C99-created region, reads slot 100, and writes slot 200
        with CxlShmRegion.open(shm_path, require_private_mode=True) as py_reg:
            py_info, py_bytes = py_reg.read_bytes(100)
            assert py_bytes == c_payload
            assert py_info.layer_index == 7
            assert py_info.token_count == 512
            assert py_info.prefix_hash_lo == 0xDEADBEEF01020304

            py_payload = b"written-by-Python-read-by-C99-zero-copy"
            py_reg.publish(
                200,
                py_payload,
                owner_id=2,
                prefix_hash_lo=0xCAFE000012345678,
                layer_index=9,
                token_count=256,
            )

        # C99 reads Python-published slot 200 and validates CRC-32
        r_slot = _CxlSlotInfoC()
        r_ptr = ctypes.POINTER(ctypes.c_uint8)()
        assert lib.oecp_cxl_shm_read_view(c_reg, 200, ctypes.byref(r_slot), ctypes.byref(r_ptr)) == int(OECP_OK)
        assert r_slot.layer_index == 9
        assert r_slot.token_count == 256
        assert r_slot.prefix_hash_lo == 0xCAFE000012345678
        assert ctypes.string_at(r_ptr, r_slot.payload_len) == py_payload

        # A verified read must still reject corruption after an earlier successful read.
        with shm_path.open("r+b") as f:
            f.seek(r_slot.data_offset + len(py_payload) - 1)
            f.write(b"\x00")
        status = lib.oecp_cxl_shm_read_view(c_reg, 200, ctypes.byref(r_slot), ctypes.byref(r_ptr))
        assert status == int(OECP_ERR_INTEGRITY)
    finally:
        lib.oecp_cxl_shm_close(c_reg)

    # 5. Parity regression: crafted dir_offset = 2^64 - 2048, max_slots = 32 (valid CRC-32)
    # MUST be rejected by BOTH C99 and Python with OECP_ERR_INTEGRITY (no wrap/SIGSEGV).
    import struct

    crafted_path = tmp_path / "crafted_wrap.cxlshm"
    with CxlShmRegion.create(crafted_path, data_capacity=4096, max_slots=32):
        pass
    wrap_dir_offset = (1 << 64) - 2048
    prefix = struct.pack(
        "<4sIIIQQQQ",
        CXL_MAGIC,
        1,
        64,
        32,
        8192,
        wrap_dir_offset,
        4096,
        4096,
    )
    hcrc = zlib.crc32(prefix) & 0xFFFFFFFF
    with open(crafted_path, "r+b") as f:
        f.seek(0)
        f.write(prefix + struct.pack("<I", hcrc))

    lib.oecp_cxl_shm_open.argtypes = [ctypes.c_char_p, ctypes.c_bool, ctypes.POINTER(ctypes.c_void_p)]
    lib.oecp_cxl_shm_open.restype = ctypes.c_int
    bad_reg = ctypes.c_void_p()
    assert lib.oecp_cxl_shm_open(str(crafted_path).encode(), True, ctypes.byref(bad_reg)) == int(OECP_ERR_INTEGRITY)
    with pytest.raises(OecpError) as exc:
        CxlShmRegion.open(crafted_path, require_private_mode=True)
    assert exc.value.code is OECP_ERR_INTEGRITY
