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


def test_sandrunes_mixed_token_head_frames(upstream_codec):
    """SandRunes frames opaque CHUNKs; NeuralSplice interprets and re-emits their rows."""
    pytest.importorskip("numpy")
    desc = {"version": 1, "model_id": "mixed", "n_layer": 1, "n_head_kv": 2,
            "head_dim": 4, "head_dim_v": 8, "n_tokens": 2, "pos0": 0, "rope_style": "split_half",
            "rope_theta": 1e4, "k": {"encoding": "int8_per_token_head"}, "v": {"encoding": "int4_per_token_head"}}
    k = b"".join(struct.pack("<4bf", -128, -1, i, 127, i + 1) for i in range(4))
    v = b"".join(struct.pack("<II", 0xFE765410, 0x3F800000 + i) for i in range(4))
    stream = upstream_codec.encode_xkv1_stream(desc, [(0, 0, 0, 2, k), (0, 1, 0, 2, v)], tokens=[11, 19])
    xkv = Path(__file__).resolve().parents[2] / "xkv-bridge"
    result = subprocess.run([sys.executable, "-c", """
import sys
from xkv import wire

seq = wire.read(sys.stdin.buffer.read())
assert seq.k[0].decode()[1, 1, 0] == -512 and seq.v[0].decode()[1, 1, 1] == -2
w = wire.Writer(lambda parts: sys.stdout.buffer.write(b"".join(parts)), seq.desc)
w.tokens(seq.tokens)
w.layer(0, seq.k[0], seq.v[0], 2)
w.end()
"""], env={**os.environ, "PYTHONPATH": str(xkv)}, input=stream, stdout=subprocess.PIPE, check=True, timeout=10)
    received = upstream_codec.decode_xkv1_stream(result.stdout)
    assert received["tokens"] == [11, 19]
    assert received["chunks"] == {(0, 0): [(0, 2, k)], (0, 1): [(0, 2, v)]}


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
