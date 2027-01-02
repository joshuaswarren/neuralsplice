"""Opt-in, model-free compatibility against an operator-provided SandRunes checkout."""

import json
import os
import socket
import struct
import subprocess
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

from oecp.cxl_shm import CxlShmRegion
from oecp.errors import OECP_ERR_INVALID_ARG, OECP_ERR_UNSUPPORTED
from oecp.uds_bin import UdsOpcode, recv_frame, send_frame


@pytest.fixture(scope="module")
def source():
    if not (source := os.environ.get("SANDRUNES_SRC")):
        pytest.skip("set SANDRUNES_SRC to the SandRunes checkout")
    root = Path(source).resolve(strict=True)
    assert (root / "include/oecp.h").is_file(), "SandRunes checkout must include #395"
    return root


def test_actual_sandrunes_dispatcher(source, tmp_path):
    if sys.platform != "linux":
        pytest.skip("uses GNU linker section GC to drop unused llama dependencies")
    peer = tmp_path / "uds-peer"
    build = tmp_path / "build"
    # Newer SandRunes generates engine metadata at configure time; no model build is needed.
    if (source / "src/sandrune-build.h.in").is_file():
        subprocess.run(["cmake", "-S", str(source), "-B", str(build), "-DLLAMA_BUILD_COMMON=OFF",
                        "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_TOOLS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF"],
                       check=True, timeout=45)
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O1", "-ffunction-sections",
                    "-fdata-sections", "-Wl,--gc-sections", "-pthread", "-I", str(source / "include"),
                    "-I", str(source / "ggml/include"), "-I", str(build / "src"), str(source / "src/llama-oecp.cpp"),
                    str(Path(__file__).with_name("sandrunes_uds_peer.cpp")), "-o", str(peer)],
                   check=True, timeout=45)
    client, child = socket.socketpair()
    with subprocess.Popen([str(peer), str(child.fileno())], pass_fds=(child.fileno(),)) as server, child, client:
        child.close()
        client.settimeout(3)

        def call(opcode, payload=b"", status=0):
            send_frame(client, opcode, 0x123456789, payload=payload)
            reply = recv_frame(client)
            assert (reply.version, reply.opcode, reply.req_id) == (1, opcode, 0x123456789)
            assert reply.status_or_flags == status
            return reply.payload

        assert call(UdsOpcode.OP_PING) == b""
        assert json.loads(call(UdsOpcode.OP_GET_CAPABILITIES)) == {"oecp_version": "1.0"}
        assert call(UdsOpcode.OP_PREFILL, status=OECP_ERR_INVALID_ARG) == b""
        assert call(UdsOpcode.OP_SESSION_OPEN, struct.pack("<IIQ", 245760, 1, 42)) == b""
        assert call(UdsOpcode.OP_PREFILL, struct.pack("<4I", 7, 2, 11, 19)) == struct.pack("<I", 23)
        for op in (UdsOpcode.OP_STATE_DESCRIBE, UdsOpcode.OP_STATE_EXPORT, UdsOpcode.OP_STATE_IMPORT):
            assert call(op, status=OECP_ERR_UNSUPPORTED) == b""
        assert call(UdsOpcode.OP_SESSION_CLOSE) == b""
        client.shutdown(socket.SHUT_WR)
        assert server.wait(timeout=3) == 0


@pytest.fixture
def upstream_codec(source, monkeypatch):
    spec = spec_from_file_location("sandrunes_neuralsplice", source / "tools/sandrune/neuralsplice.py")
    sr = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, sr)
    spec.loader.exec_module(sr)
    if not sr.is_cxl_shm_available():
        pytest.skip("OCXL requires POSIX mmap/fcntl")
    return sr


def test_sandrunes_xkv_in_ocxl_round_trip(upstream_codec, tmp_path):
    sr = upstream_codec
    desc = {"version": 1, "model_id": "fixture", "n_layer": 1, "n_head_kv": 1,
            "head_dim": 2, "head_dim_v": 2, "n_tokens": 2}
    chunks = [(0, 0, 0, 2, b"\x00" * 8), (0, 1, 0, 2, b"\x01" * 8)]
    stream = sr.encode_xkv1_stream(desc, chunks, tokens=[11, 19])
    arena = tmp_path / "bridge.ocxl"
    producer = sr.CxlShmRegion.create(arena, 8192, max_slots=8)
    try:
        producer.publish(1, stream, token_count=2)
        with CxlShmRegion.open(arena) as consumer:
            slot, view = consumer.read_view(1)
            with view:
                assert slot.token_count == 2 and view == stream
                assert sr.decode_xkv1_stream(view, verify_only=True)["descriptor"] == desc
                assert sr.decode_xkv1_stream(view)["tokens"] == [11, 19]
                consumer.publish(2, view, token_count=2)
        assert producer.read_slot(2)[1] == stream
    finally:
        producer.close()


@pytest.mark.parametrize(("k_bits", "v_bits"), [(0, 0), (0, 4), (8, 4)],
                         ids=["q8_0", "q8_0-k-int4-v", "int8-k-int4-v"])
def test_quantized_xkv_both_directions(upstream_codec, k_bits, v_bits):
    """SandRunes frames opaque tensor bytes; NeuralSplice must decode and repack them exactly."""
    pytest.importorskip("numpy")
    sr = upstream_codec

    def fmt(bits):
        if not bits:
            return {"encoding": "q8_0"}
        return {"encoding": "mlx_affine", "bits": bits, "group_size": 32, "scale_dtype": "f16"}

    desc = {"version": 1, "model_id": "fixture", "n_layer": 1, "n_head_kv": 1,
            "head_dim": 32, "head_dim_v": 32, "n_tokens": 2, "pos0": 0, "rope_style": "split_half",
            "rope_theta": 1e4, "k": fmt(k_bits), "v": fmt(v_bits)}
    chunks = []
    for i in range(2):
        k = b"\x01" * 32 + struct.pack("<ee", 1, -2 - i) if k_bits else struct.pack("<e32b", 0.5, *[-2 - 2 * i] * 32)
        v = b"\x21" * 16 + struct.pack("<ee", 2, i) if v_bits else struct.pack("<e32b", 1, *[2 + i] * 32)
        chunks.extend([(0, 0, i, 1, k), (0, 1, i, 1, v)])
    stream = sr.encode_xkv1_stream(desc, chunks, tokens=[11, 19])
    xkv = Path(__file__).resolve().parents[2] / "xkv-bridge"
    reply = subprocess.run([sys.executable, "-c", """
import sys
import numpy as np
from xkv import wire

seq = wire.read(sys.stdin.buffer.read())
for i in range(2):
    np.testing.assert_array_equal(seq.k[0].decode()[0, i], [-1 - i] * 32)
    row = [2, 4] if seq.desc.v.bits == 4 else [2, 2]
    np.testing.assert_array_equal(seq.v[0].decode()[0, i], np.tile(row, 16) + i)
w = wire.Writer(lambda parts: sys.stdout.buffer.write(b''.join(parts)), seq.desc)
w.tokens(seq.tokens)
w.layer(0, seq.k[0], seq.v[0], 1)
w.end()
"""], env={**os.environ, "PYTHONPATH": str(xkv)}, input=stream, stdout=subprocess.PIPE, check=True, timeout=45).stdout
    received = sr.decode_xkv1_stream(reply)
    assert received["tokens"] == [11, 19]
    assert received["chunks"] == sr.decode_xkv1_stream(stream)["chunks"]
    assert reply == sr.encode_xkv1_stream(received["descriptor"], chunks, tokens=[11, 19])
    damaged = bytearray(reply)
    damaged[-25] ^= 1  # final tensor byte, just before END
    with pytest.raises(sr.OecpError, match="CRC"):
        sr.decode_xkv1_stream(damaged, verify_only=True)


def test_neuralsplice_xkv_reads_across_sandrunes_ocxl(upstream_codec, tmp_path):
    pytest.importorskip("numpy")
    sr = upstream_codec
    blob = tmp_path / "xkv.bin"
    arena = tmp_path / "bridge.ocxl"
    xkv = Path(__file__).resolve().parents[2] / "xkv-bridge"
    env = {**os.environ, "PYTHONPATH": str(xkv)}
    # Lanes are deliberately independent; exchange a wire artifact, not imports.
    subprocess.run([sys.executable, "-c", """
import sys
from pathlib import Path
import numpy as np
from xkv import wire
from xkv.tensor import encode

fmt = wire.TensorFormat('f16')
parts = []
writer = wire.Writer(wire.collect(parts), wire.Descriptor('fixture', 1, 1, 2, 2,
                     'split_half', 1e4, 2, 0, fmt, fmt, next_token=23))
writer.tokens(np.array([11, 19]))
writer.layer(0, encode(np.zeros((1, 2, 2)), 'f16'), encode(np.ones((1, 2, 2)), 'f16'), 2)
writer.end()
Path(sys.argv[1]).write_bytes(b''.join(parts))
""", str(blob)], env=env, check=True, timeout=10)
    producer = sr.CxlShmRegion.create(arena, 8192, max_slots=8)
    try:
        producer.publish(1, blob.read_bytes(), token_count=2)
        with CxlShmRegion.open(arena) as consumer:
            slot, view = consumer.read_view(1)
            with view:
                assert sr.decode_xkv1_stream(view, verify_only=True)["descriptor"]["next_token"] == 23
            subprocess.run([sys.executable, "-c", """
import mmap
import sys
from xkv import wire

with open(sys.argv[1], 'rb') as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as arena:
    offset, length = map(int, sys.argv[2:])
    with memoryview(arena)[offset:offset + length] as view:
        seq = wire.read(view)
        assert seq.tokens.tolist() == [11, 19]
        assert seq.k[0].decode().sum() == 0 and seq.v[0].decode().sum() == 4
""", str(arena), str(slot.data_offset), str(slot.payload_len)], env=env, check=True, timeout=10)
    finally:
        producer.close()
