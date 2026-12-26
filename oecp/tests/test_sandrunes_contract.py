"""SandRunes contract tests: OECP native UDS framing + Python OCXL/XKV interop
against an opted-in upstream checkout.

Opt in with SANDRUNES_SRC=<checkout root>. The tests compile that checkout's
C99 reference (``oecp/c``) and call it through ctypes, and drive its XKV v1
codec (``xkv-bridge/xkv``) in a subprocess interpreter — always the real
upstream source, never a re-implemented model and never remote code (the
checkout must already exist locally; nothing is fetched). Unset (the default)
or a checkout missing one side skips that side's tests.

Contract verified (docs/standard/SPEC.md §4 & §7.2, xkv-bridge/SPEC.md):
1. UDS opcode table: ``oecp.h`` ``oecp_uds_opcode`` == ``oecp.uds_bin.UdsOpcode``.
2. 24-byte UDS frame header codec: Python <-> C99 parity in both directions
   for every opcode, plus OECP_ERR_CAPACITY / OECP_ERR_INTEGRITY parity.
3. OCXL (``cxl_shm``) binary layout constants: ``oecp_shm.h`` defines ==
   ``oecp.cxl_shm`` module constants and struct sizes.
4. Zero-copy bridge: C99 publish -> Python ``read_view()`` memoryview over the
   mmap (not a copy); Python publish -> C99 ``oecp_cxl_shm_read_view``; both
   CRC-32 verified.
5. XKV-over-OCXL bridge shape: one upstream XKV1 frame stream (DESCRIPTOR,
   TOKENS, CHUNK..., END) rides as a single OCXL slot payload; the zero-copy
   view hands those bytes to the upstream ``xkv.read`` parser, which decodes
   the identical K/V tensors; a corrupted slot payload is refused fail-closed.
   No new API is exercised or invented: the existing ``CxlShmRegion.read_view``
   IS the zero-copy view and ``xkv.read`` already consumes buffers.

State opcodes: 0x0030-0x0032 exist in the wire enum (both languages) but
nothing dispatches them — a stock ``UdsBinServer`` answers only OP_PING and
refuses every other opcode with OECP_ERR_UNSUPPORTED (SPEC §2 fail-closed),
and the C99 reference contains no UDS server at all.
"""

from __future__ import annotations

import ctypes
import json
import mmap
import os
import re
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from oecp.cxl_shm import (
    CXL_CACHE_LINE,
    CXL_DEFAULT_SLOTS,
    CXL_DIR_OFFSET,
    CXL_MAGIC,
    CXL_MAX_SLOTS_LIMIT,
    CXL_PAGE_BYTES,
    CXL_SLOT_BYTES,
    CXL_SLOT_SEALED,
    CXL_SLOT_VALID,
    CXL_VERSION,
    _SLOT_STRUCT,
    CxlShmRegion,
    is_cxl_shm_available,
)
from oecp.errors import (
    OECP_ERR_CAPACITY,
    OECP_ERR_INTEGRITY,
    OECP_ERR_UNSUPPORTED,
    OECP_OK,
    OecpError,
)
from oecp.uds_bin import (
    UDS_HEADER_SIZE,
    UDS_MAGIC,
    UDS_MAX_PAYLOAD,
    UdsBinClient,
    UdsBinServer,
    UdsOpcode,
    decode_header,
    encode_header,
)

pytestmark = pytest.mark.skipif(not os.environ.get("SANDRUNES_SRC"), reason="opt-in: set SANDRUNES_SRC to a local checkout root")

CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")

_STATE_OPCODES = {"STATE_DESCRIBE": 0x0030, "STATE_EXPORT": 0x0031, "STATE_IMPORT": 0x0032}

# Subprocess XKV leg: the lane boundary (tools/boundaries.py) forbids this
# lane importing `xkv`, so the upstream codec runs in its own interpreter,
# exactly like composer drives tests/fake_xkv.py.
_XKV_SCRIPT = """
import json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from xkv import tensor, wire

def build():
    L, H, D, S = 2, 2, 8, 5
    fmt = wire.TensorFormat("f16")
    desc = wire.Descriptor("sandrunes-contract", L, H, D, D, "split_half", 1e4, S, 0, fmt, fmt, next_token=77)
    ks = [tensor.encode(np.full((H, S, D), 100.0 * i + 1, np.float32), "f16") for i in range(L)]
    vs = [tensor.encode(np.full((H, S, D), -(100.0 * i + 1), np.float32), "f16") for i in range(L)]
    out = []
    w = wire.Writer(wire.collect(out), desc)
    w.tokens(np.arange(S, dtype=np.uint32))
    for i in range(L):
        w.layer(i, ks[i], vs[i], S)
    w.end()
    print(json.dumps({
        "stream": b"".join(out).hex(),
        "magic": wire.MAGIC.decode(),
        "frame_size": wire.FRAME.size,
        "expected_k": [np.full((H, S, D), 100.0 * i + 1, np.float32).tolist() for i in range(L)],
        "expected_v": [np.full((H, S, D), -(100.0 * i + 1), np.float32).tolist() for i in range(L)],
        "tokens": list(range(S)),
        "model_id": desc.model_id,
        "next_token": desc.next_token,
    }))

def consume(hex_stream):
    seq = wire.read(bytes.fromhex(hex_stream))
    print(json.dumps({
        "model_id": seq.desc.model_id,
        "next_token": seq.desc.next_token,
        "tokens": [int(t) for t in seq.tokens],
        "k": [seq.k[i].decode().tolist() for i in range(seq.desc.n_layer)],
        "v": [seq.v[i].decode().tolist() for i in range(seq.desc.n_layer)],
    }))

build() if sys.argv[2] == "build" else consume(sys.argv[3])
"""


def _native_dir() -> Path | None:
    d = Path(os.environ["SANDRUNES_SRC"]) / "oecp" / "c"
    return d if all((d / f).is_file() for f in ("oecp.h", "oecp.c", "oecp_shm.h", "oecp_shm.c")) else None


def _xkv_dir() -> Path | None:
    d = Path(os.environ["SANDRUNES_SRC"]) / "xkv-bridge" / "xkv"
    return d if (d / "wire.py").is_file() else None


def _run_xkv(mode: str, *args: str) -> dict:
    res = subprocess.run(
        [sys.executable, "-c", _XKV_SCRIPT, str(_xkv_dir()), mode, *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if res.returncode != 0:
        if "numpy" in res.stderr:
            pytest.skip(f"xkv interpreter lacks numpy: {res.stderr.strip()}")
        pytest.fail(f"xkv {mode} leg failed: {res.stderr}")
    return json.loads(res.stdout)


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


@pytest.fixture(scope="session")
def native_lib(tmp_path_factory):
    if CC is None:
        pytest.skip("no C99 compiler found")
    c_dir = _native_dir()
    if c_dir is None:
        pytest.skip("SANDRUNES_SRC checkout has no oecp/c native reference")
    lib_file = tmp_path_factory.mktemp("sandrunes-native") / "liboecp.so"
    subprocess.run(
        [CC, "-std=c99", "-D_POSIX_C_SOURCE=200809L", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic", "-fPIC", "-shared", str(c_dir / "oecp.c"), str(c_dir / "oecp_shm.c"), "-o", str(lib_file)],
        check=True,
        capture_output=True,
        text=True,
    )
    return ctypes.CDLL(str(lib_file))


def _bind_uds(lib) -> None:
    lib.oecp_uds_header_encode.argtypes = [ctypes.POINTER(_UdsHeaderC), ctypes.c_char_p]
    lib.oecp_uds_header_encode.restype = ctypes.c_int
    lib.oecp_uds_header_decode.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.POINTER(_UdsHeaderC)]
    lib.oecp_uds_header_decode.restype = ctypes.c_int


def _bind_cxl(lib) -> None:
    lib.oecp_cxl_shm_create.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_bool, ctypes.POINTER(ctypes.c_void_p)]
    lib.oecp_cxl_shm_create.restype = ctypes.c_int
    lib.oecp_cxl_shm_publish.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(_CxlSlotInfoC)]
    lib.oecp_cxl_shm_publish.restype = ctypes.c_int
    lib.oecp_cxl_shm_read_view.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(_CxlSlotInfoC), ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8))]
    lib.oecp_cxl_shm_read_view.restype = ctypes.c_int
    lib.oecp_cxl_shm_close.argtypes = [ctypes.c_void_p]
    lib.oecp_cxl_shm_close.restype = None


# --- 1. UDS opcode table: native header == Python IntEnum -------------------

def test_uds_opcode_table_matches_native_header() -> None:
    c_dir = _native_dir()
    if c_dir is None:
        pytest.skip("SANDRUNES_SRC checkout has no oecp/c native reference")
    body = re.search(r"typedef enum oecp_uds_opcode \{(.*?)\}", (c_dir / "oecp.h").read_text(), re.S).group(1)
    native = {name: int(value, 16) for name, value in re.findall(r"OECP_UDS_OP_(\w+)\s*=\s*0x([0-9A-Fa-f]+)u?", body)}
    py = {m.name.removeprefix("OP_"): int(m) for m in UdsOpcode}
    assert native == py, (native, py)
    # The state family must be present in both tables even though nothing dispatches it.
    for name, value in _STATE_OPCODES.items():
        assert native[name] == value == py[name]


# --- 2. 24-byte UDS header codec parity, both directions --------------------

def test_uds_header_codec_parity_both_directions(native_lib) -> None:
    lib = native_lib
    _bind_uds(lib)
    for op in UdsOpcode:
        req_id, flags, plen = 0x0123456789ABCDEF + int(op), int(op) & 0x07, 256 + int(op)
        py_wire = encode_header(op, req_id, flags, plen)
        assert len(py_wire) == UDS_HEADER_SIZE == 24

        # Python encode -> C decode
        hdr = _UdsHeaderC()
        assert lib.oecp_uds_header_decode(py_wire, UDS_MAX_PAYLOAD, ctypes.byref(hdr)) == int(OECP_OK)
        assert (hdr.magic, hdr.version, hdr.opcode, hdr.req_id, hdr.status_or_flags, hdr.payload_len) == (int.from_bytes(UDS_MAGIC, "little"), 1, int(op), req_id, flags, plen)

        # C encode -> Python decode
        hdr_in = _UdsHeaderC(magic=int.from_bytes(UDS_MAGIC, "little"), version=1, opcode=int(op), req_id=req_id, status_or_flags=flags, payload_len=plen)
        c_wire = ctypes.create_string_buffer(UDS_HEADER_SIZE)
        assert lib.oecp_uds_header_encode(ctypes.byref(hdr_in), c_wire) == int(OECP_OK)
        assert decode_header(c_wire.raw) == (1, int(op), req_id, flags, plen)


def test_uds_header_error_parity_capacity_and_integrity(native_lib) -> None:
    lib = native_lib
    _bind_uds(lib)
    oversize = struct.pack("<4sHHQII", UDS_MAGIC, 1, int(UdsOpcode.OP_PREFILL), 1, 0, UDS_MAX_PAYLOAD + 1)
    with pytest.raises(OecpError) as exc:
        encode_header(UdsOpcode.OP_PREFILL, 1, 0, UDS_MAX_PAYLOAD + 1)
    assert exc.value.code is OECP_ERR_CAPACITY
    assert lib.oecp_uds_header_decode(oversize, UDS_MAX_PAYLOAD, ctypes.byref(_UdsHeaderC())) == int(OECP_ERR_CAPACITY)

    bad_magic = struct.pack("<4sHHQII", b"OECX", 1, 1, 1, 0, 0)
    with pytest.raises(OecpError) as exc:
        decode_header(bad_magic)
    assert exc.value.code is OECP_ERR_INTEGRITY
    assert lib.oecp_uds_header_decode(bad_magic, UDS_MAX_PAYLOAD, ctypes.byref(_UdsHeaderC())) == int(OECP_ERR_INTEGRITY)


# --- 3. OCXL layout constants: native defines == Python ----------------------

def test_ocxl_layout_constants_match_native_header() -> None:
    c_dir = _native_dir()
    if c_dir is None:
        pytest.skip("SANDRUNES_SRC checkout has no oecp/c native reference")
    text = (c_dir / "oecp_shm.h").read_text()
    defs = {name: int(value, 0) for name, value in re.findall(r"#define OECP_CXL_(\w+)\s+(0x[0-9A-Fa-f]+|\d+)u?", text)}
    # SLOT_VALID/SEALed are written as `(1u << n)`, not plain numbers.
    defs.update({name: 1 << int(shift) for name, shift in re.findall(r"#define OECP_CXL_(SLOT_\w+)\s+\(1u << (\d+)\)", text)})
    assert defs["MAGIC"] == int.from_bytes(CXL_MAGIC, "little") == 0x4C58434F
    assert defs["VERSION"] == CXL_VERSION
    assert defs["CACHE_LINE"] == CXL_CACHE_LINE
    assert defs["DIR_OFFSET"] == CXL_DIR_OFFSET
    assert defs["SLOT_BYTES"] == CXL_SLOT_BYTES == _SLOT_STRUCT.size == 64
    assert defs["DEFAULT_SLOTS"] == CXL_DEFAULT_SLOTS
    assert defs["MAX_SLOTS"] == CXL_MAX_SLOTS_LIMIT
    assert defs["PAGE_BYTES"] == CXL_PAGE_BYTES
    assert defs["SLOT_VALID"] == CXL_SLOT_VALID and defs["SLOT_SEALED"] == CXL_SLOT_SEALED


# --- 4. Zero-copy bridge: native publish -> Python view, and back ------------

@pytest.mark.skipif(not is_cxl_shm_available(), reason="cxl_shm requires a POSIX host with mmap/fcntl")
def test_ocxl_zero_copy_view_is_native_publisher_and_back(tmp_path: Path, native_lib) -> None:
    lib = native_lib
    _bind_cxl(lib)
    shm = tmp_path / "sandrunes.cxlshm"
    reg = ctypes.c_void_p()
    assert lib.oecp_cxl_shm_create(str(shm).encode(), 8192, 8, True, ctypes.byref(reg)) == int(OECP_OK)
    try:
        payload = b"published-by-native-read-by-python-zero-copy"
        slot = _CxlSlotInfoC()
        assert lib.oecp_cxl_shm_publish(reg, 1, 100, 0xDEADBEEF01020304, 7, 512, payload, len(payload), ctypes.byref(slot)) == int(OECP_OK)

        with CxlShmRegion.open(shm, require_private_mode=True) as py_reg:
            info, view = py_reg.read_view(100)
            # Zero-copy: the view is a slice of the mapped region, not a copy.
            assert isinstance(view, memoryview) and isinstance(view.obj, mmap.mmap)
            assert bytes(view) == payload
            assert (info.prefix_hash_lo, info.layer_index, info.token_count, info.payload_crc32) == (0xDEADBEEF01020304, 7, 512, zlib.crc32(payload) & 0xFFFFFFFF)
            view.release()

            py_reg.publish(200, b"published-by-python-read-by-native-zero-copy", owner_id=2, prefix_hash_lo=0xCAFE, layer_index=9, token_count=256)

        r_slot, r_ptr = _CxlSlotInfoC(), ctypes.POINTER(ctypes.c_uint8)()
        assert lib.oecp_cxl_shm_read_view(reg, 200, ctypes.byref(r_slot), ctypes.byref(r_ptr)) == int(OECP_OK)
        assert ctypes.string_at(r_ptr, r_slot.payload_len) == b"published-by-python-read-by-native-zero-copy"
        assert r_slot.payload_crc32 == zlib.crc32(b"published-by-python-read-by-native-zero-copy") & 0xFFFFFFFF
    finally:
        lib.oecp_cxl_shm_close(reg)


# --- 5. XKV-over-OCXL bridge shape -------------------------------------------

@pytest.mark.skipif(not is_cxl_shm_available(), reason="cxl_shm requires a POSIX host with mmap/fcntl")
def test_xkv1_frame_stream_rides_one_ocxl_slot_zero_copy(tmp_path: Path) -> None:
    if _xkv_dir() is None:
        pytest.skip("SANDRUNES_SRC checkout has no xkv-bridge/xkv codec")
    built = _run_xkv("build")
    assert built["magic"] == "XKV1" and built["frame_size"] == 24  # SPEC §4 framed-stream header
    stream = bytes.fromhex(built["stream"])

    got = None
    with CxlShmRegion.create(tmp_path / "xkv.cxlshm", data_capacity=max(8192, len(stream) * 2), max_slots=8) as region:
        region.publish(300, stream, prefix_hash_lo=zlib.crc32(stream) & 0xFFFFFFFF, layer_index=0, token_count=len(built["tokens"]))
        info, view = region.read_view(300)
        assert isinstance(view.obj, mmap.mmap) and bytes(view) == stream  # zero-copy passthrough
        got = _run_xkv("consume", view.tobytes().hex())
        view.release()

        # Flip one stored payload byte underneath the published stream (the slot's
        # recorded CRC no longer matches): read_view must refuse it fail-closed.
        tamper = mmap.mmap(os.open(tmp_path / "xkv.cxlshm", os.O_RDWR), 0)
        tamper[info.data_offset + 10] ^= 0xFF
        tamper.flush()
        tamper.close()
        with pytest.raises(OecpError) as corrupted:
            region.read_view(300)
        assert corrupted.value.code is OECP_ERR_INTEGRITY

    assert got["model_id"] == built["model_id"]
    assert got["next_token"] == built["next_token"]
    assert got["tokens"] == built["tokens"]
    assert got["k"] == built["expected_k"]
    assert got["v"] == built["expected_v"]


# --- 6. State opcodes are wired nowhere: fail closed -------------------------

def test_stock_server_dispatches_only_ping_and_refuses_state_opcodes(tmp_path: Path) -> None:
    with UdsBinServer(tmp_path / "sandrunes.sock") as server, UdsBinClient(tmp_path / "sandrunes.sock") as client:
        assert client.ping(b"hi") == b"hi"  # the only opcode wired by default
        for op in (*_STATE_OPCODES.values(), 0x7FFF):
            with pytest.raises(OecpError) as refused:
                client.call(op, b"")
            assert refused.value.code is OECP_ERR_UNSUPPORTED
