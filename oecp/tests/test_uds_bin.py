"""Round-trip, permission, SCM_RIGHTS, and negative-control tests for OECP-1 `uds_bin`."""

from __future__ import annotations

import array
import os
import socket
import stat
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from oecp import discover
from oecp.errors import (
    ALL_STATUS_CODES,
    OECP_ERR_CAPACITY,
    OECP_ERR_INTEGRITY,
    OECP_ERR_INTERNAL,
    OECP_ERR_INVALID_ARG,
    OECP_ERR_UNSUPPORTED,
    OECP_OK,
    OecpError,
)
from oecp.uds_bin import (
    UDS_HEADER_SIZE,
    UDS_HEADER_STRUCT,
    UDS_MAGIC,
    UDS_MAX_PAYLOAD,
    UDS_SOCKET_MODE,
    UdsBinClient,
    UdsBinServer,
    UdsFrame,
    UdsOpcode,
    decode_header,
    encode_header,
    is_uds_bin_available,
    probe_uds_bin,
    recv_frame,
    send_frame,
    verify_socket_permissions,
)

pytestmark = pytest.mark.skipif(not is_uds_bin_available(), reason="AF_UNIX not available on this platform")


def test_header_encode_decode_and_bounds():
    hdr = encode_header(UdsOpcode.OP_VERIFY_BATCH, 0x1122334455667788, 0x05, 1024)
    assert len(hdr) == UDS_HEADER_SIZE == 24
    assert hdr[:4] == UDS_MAGIC
    assert decode_header(hdr) == (1, int(UdsOpcode.OP_VERIFY_BATCH), 0x1122334455667788, 0x05, 1024)

    # Oversized payload rejected before any allocation with OECP_ERR_CAPACITY.
    with pytest.raises(OecpError) as exc:
        encode_header(UdsOpcode.OP_PING, 1, 0, UDS_MAX_PAYLOAD + 1)
    assert exc.value.code is OECP_ERR_CAPACITY

    bad_size_hdr = UDS_HEADER_STRUCT.pack(UDS_MAGIC, 1, int(UdsOpcode.OP_PING), 1, 0, UDS_MAX_PAYLOAD + 1)
    with pytest.raises(OecpError) as exc:
        decode_header(bad_size_hdr)
    assert exc.value.code is OECP_ERR_CAPACITY

    # Bad magic -> OECP_ERR_INTEGRITY
    bad_magic_hdr = UDS_HEADER_STRUCT.pack(b"NOPE", 1, int(UdsOpcode.OP_PING), 1, 0, 0)
    with pytest.raises(OecpError) as exc:
        decode_header(bad_magic_hdr)
    assert exc.value.code is OECP_ERR_INTEGRITY

    # Bad version -> OECP_ERR_INTEGRITY
    bad_ver_hdr = UDS_HEADER_STRUCT.pack(UDS_MAGIC, 9, int(UdsOpcode.OP_PING), 1, 0, 0)
    with pytest.raises(OecpError) as exc:
        decode_header(bad_ver_hdr)
    assert exc.value.code is OECP_ERR_INTEGRITY

    # Truncated header -> OECP_ERR_INTEGRITY
    with pytest.raises(OecpError) as exc:
        decode_header(hdr[:10])
    assert exc.value.code is OECP_ERR_INTEGRITY


@pytest.mark.parametrize("kind", ["wide-array", "wide-view", "bytes"])
@pytest.mark.parametrize("short_write", [0, 1, UDS_HEADER_SIZE, UDS_HEADER_SIZE + 19, None])
def test_large_frame_sends_original_buffer_and_completes_short_writes(short_write, kind):
    # The 19-byte partial body splits an element. Both the header length and
    # the sendall tail offset must count bytes, including for a bare array.
    source = array.array("I", range(2048 if kind == "bytes" else 16384))
    payload = {"wide-array": source, "wide-view": memoryview(source), "bytes": bytes(source)}[kind]
    wire = bytearray()
    calls = []

    class Sender(socket.socket):
        def sendmsg(self, parts, ancillary=(), flags=0, address=None):
            calls.append(ancillary)
            header, body = parts
            if kind == "wide-array":
                assert memoryview(body).obj is source
            else:
                assert body is payload
            data = header + bytes(body)
            wire.extend(data[:short_write])
            return len(wire)

        def sendall(self, part, flags=0):
            assert part
            wire.extend(part)

    with Sender() as sender:
        if short_write == 0:
            with pytest.raises(OSError, match="no progress"):
                send_frame(sender, UdsOpcode.OP_PREFILL, 42, payload=payload)
            assert not wire
            return
        send_frame(sender, UdsOpcode.OP_PREFILL, 42, payload=payload)
    assert calls == [[]]
    expected = bytes(source)
    assert wire == encode_header(UdsOpcode.OP_PREFILL, 42, 0, len(expected)) + expected


def test_large_frame_without_sendmsg_uses_sendall():
    payload = bytes(UDS_MAX_PAYLOAD)
    wire = bytearray()

    class Sender:
        sendall = wire.extend

    send_frame(Sender(), UdsOpcode.OP_PREFILL, 42, payload=payload)
    assert wire == encode_header(UdsOpcode.OP_PREFILL, 42, 0, len(payload)) + payload


@pytest.mark.parametrize("payload", [memoryview(b"abcdef")[::2], array.array("I", [1, 2, 3])])
def test_buffer_payload_round_trips_with_following_frame(payload):
    sender, receiver = socket.socketpair()
    with sender, receiver:
        send_frame(sender, UdsOpcode.OP_PREFILL, 42, payload=payload)
        send_frame(sender, UdsOpcode.OP_PING, 43)
        assert recv_frame(receiver).payload == bytes(payload)
        assert recv_frame(receiver).req_id == 43


def test_cross_family_parity_sends_wide_buffers_exactly_even_with_a_following_frame():
    # Regression: a payload buffer wider than one byte per element used to be
    # sent with its element count instead of its byte count, corrupting that
    # frame and desynchronizing the next frame on the wire. Every buffer
    # family must round-trip byte-exactly, through sendall and sendmsg.
    small = [
        b"\x01\x02\x03\x04\x05",
        bytearray(b"wide-buffer"),
        memoryview(b"contiguous-view"),
        array.array("I", [1, 2, 3, 4]),
        array.array("H", [258, 514]),
        array.array("Q", [0x1122334455667788]),
    ]
    # 8192+ bytes forces the sendmsg path with a real socket.
    wide = array.array("I", range(4096))
    for payload in [*small, wide, bytes(wide), memoryview(wide)]:
        expected = bytes(payload)
        sender, receiver = socket.socketpair()
        with sender, receiver:
            send_frame(sender, UdsOpcode.OP_PREFILL, 42, payload=payload)
            send_frame(sender, UdsOpcode.OP_PING, 43)
            assert recv_frame(receiver).payload == expected
            assert recv_frame(receiver).req_id == 43


def test_bytes_subclass_cannot_understate_wire_size():
    class Short(bytes):
        def __len__(self):
            return 1

    sender, receiver = socket.socketpair()
    with sender, receiver:
        with pytest.raises(OecpError) as exc:
            send_frame(sender, UdsOpcode.OP_PREFILL, 42, payload=Short(b"abc"), max_payload=2)
        assert exc.value.code is OECP_ERR_CAPACITY
        send_frame(sender, UdsOpcode.OP_PING, 43)
        assert recv_frame(receiver).req_id == 43


def test_wide_buffer_limit_counts_bytes_before_sending():
    payload = array.array("I", [1, 2, 3])
    sender, receiver = socket.socketpair()
    with sender, receiver:
        with pytest.raises(OecpError) as exc:
            send_frame(sender, UdsOpcode.OP_PREFILL, 42, payload=payload, max_payload=len(payload))
        assert exc.value.code is OECP_ERR_CAPACITY
        send_frame(sender, UdsOpcode.OP_PING, 43)
        assert recv_frame(receiver).req_id == 43


def test_uds_server_0600_permissions_even_under_permissive_umask(tmp_path: Path):
    sock_path = tmp_path / "oecp-test.sock"
    old_umask = os.umask(0o000)
    try:
        with UdsBinServer(sock_path) as srv:
            st = os.lstat(sock_path)
            assert stat.S_ISSOCK(st.st_mode)
            assert stat.S_IMODE(st.st_mode) == UDS_SOCKET_MODE == 0o600
            verify_socket_permissions(sock_path)
            assert probe_uds_bin(sock_path) is True
            with UdsBinClient(sock_path) as client:
                assert client.ping(b"hello-oecp") == b"hello-oecp"
            assert srv.socket_path == sock_path
    finally:
        os.umask(old_umask)
    # Clean shutdown unlinks the socket file.
    assert not sock_path.exists()
    assert probe_uds_bin(sock_path) is False


def test_uds_client_rejects_non_0600_socket_and_server_rejects_symlink(tmp_path: Path):
    sock_path = tmp_path / "perm.sock"
    with UdsBinServer(sock_path):
        os.chmod(sock_path, 0o644)
        with pytest.raises(OecpError) as exc:
            UdsBinClient(sock_path, require_private_mode=True).connect()
        assert exc.value.code is OECP_ERR_INTEGRITY
        assert probe_uds_bin(sock_path) is False
        os.chmod(sock_path, 0o600)
        assert probe_uds_bin(sock_path) is True

    # Server refuses symlink and regular file targets.
    regular = tmp_path / "regular.txt"
    regular.write_text("keep")
    with pytest.raises(OecpError) as exc:
        UdsBinServer(regular).start()
    assert exc.value.code is OECP_ERR_INVALID_ARG

    link = tmp_path / "link.sock"
    link.symlink_to(regular)
    with pytest.raises(OecpError) as exc:
        UdsBinServer(link).start()
    assert exc.value.code is OECP_ERR_INVALID_ARG


def test_uds_roundtrip_handlers_and_all_11_error_codes(tmp_path: Path):
    sock_path = tmp_path / "ops.sock"

    def handle_verify(frame: UdsFrame) -> bytes:
        tokens = struct.unpack(f"<{len(frame.payload) // 4}I", frame.payload)
        argmax = [t + 1 for t in tokens]
        return struct.pack(f"<{len(argmax)}I", *argmax)

    def handle_err(frame: UdsFrame) -> bytes:
        (code,) = struct.unpack("<I", frame.payload)
        raise OecpError(code, f"err-{code}")

    def handle_crash(_frame: UdsFrame) -> bytes:
        raise RuntimeError("boom")

    with UdsBinServer(sock_path) as srv:
        srv.register(UdsOpcode.OP_VERIFY_BATCH, handle_verify)
        srv.register(UdsOpcode.OP_PREFILL, handle_err)
        srv.register(UdsOpcode.OP_DRAFT, handle_crash)

        with UdsBinClient(sock_path) as client:
            # Verify batch round-trip
            req = struct.pack("<4I", 10, 20, 30, 40)
            reply = client.call(UdsOpcode.OP_VERIFY_BATCH, req, flags=0x1)
            assert struct.unpack("<4I", reply.payload) == (11, 21, 31, 41)

            # All 11 OECP_ERR_* codes round-trip cleanly as OecpError
            for status in ALL_STATUS_CODES:
                if status == OECP_OK:
                    continue
                with pytest.raises(OecpError) as exc:
                    client.call(UdsOpcode.OP_PREFILL, struct.pack("<I", int(status)))
                assert exc.value.code is status
                assert exc.value.name == status.name
                assert f"err-{int(status)}" in exc.value.message

            # Unhandled exception maps to OECP_ERR_INTERNAL and keeps server alive
            with pytest.raises(OecpError) as exc:
                client.call(UdsOpcode.OP_DRAFT, b"")
            assert exc.value.code is OECP_ERR_INTERNAL

            # Unknown opcode -> OECP_ERR_UNSUPPORTED; opcode 0 -> OECP_ERR_INVALID_ARG
            with pytest.raises(OecpError) as exc:
                client.call(0x9999, b"unknown")
            assert exc.value.code is OECP_ERR_UNSUPPORTED

            with pytest.raises(OecpError) as exc:
                client.call(0, b"")
            assert exc.value.code is OECP_ERR_INVALID_ARG

            # Connection still healthy after errors
            assert client.ping(b"still-alive") == b"still-alive"


def test_uds_wire_oversize_and_corrupt_header_and_unknown_status(tmp_path: Path):
    sock_path = tmp_path / "neg.sock"
    with UdsBinServer(sock_path):
        # Raw wire oversized payload -> server replies OECP_ERR_CAPACITY and stays healthy
        raw = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        raw.settimeout(3.0)
        raw.connect(os.fspath(sock_path))
        try:
            oversize_hdr = UDS_HEADER_STRUCT.pack(UDS_MAGIC, 1, int(UdsOpcode.OP_PING), 77, 0, UDS_MAX_PAYLOAD + 64)
            raw.sendall(oversize_hdr)
            reply = recv_frame(raw)
            assert reply.req_id == 77
            assert reply.status_or_flags == int(OECP_ERR_CAPACITY)
        finally:
            raw.close()

        # Raw wire bad magic -> server replies OECP_ERR_INTEGRITY
        raw2 = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        raw2.settimeout(3.0)
        raw2.connect(os.fspath(sock_path))
        try:
            raw2.sendall(UDS_HEADER_STRUCT.pack(b"BAD!", 1, int(UdsOpcode.OP_PING), 88, 0, 0))
            reply2 = recv_frame(raw2)
            assert reply2.status_or_flags == int(OECP_ERR_INTEGRITY)
        finally:
            raw2.close()

        # Server still responds to healthy clients
        assert probe_uds_bin(sock_path) is True

    # Misbehaving server replying with an unknown status code (99) -> client rejects with OECP_ERR_INTEGRITY
    s_client, s_peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        client = UdsBinClient(sock_path, require_private_mode=False)
        client._sock = s_client
        send_frame(s_peer, int(UdsOpcode.OP_PING), 1, 99, b"bogus-status")
        with pytest.raises(OecpError) as exc:
            client.call(UdsOpcode.OP_PING, b"hi")
        assert exc.value.code is OECP_ERR_INTEGRITY
    finally:
        s_client.close()
        s_peer.close()


def test_uds_timeout_idle_boundary_vs_mid_header_and_mid_payload(tmp_path: Path):
    import time

    sock_path = tmp_path / "timeout.sock"
    with UdsBinServer(sock_path, client_timeout=0.1):
        # 1. Idle connection across multiple timeout ticks stays alive and serves ping.
        with UdsBinClient(sock_path, timeout=2.0) as client:
            time.sleep(0.25)
            assert client.ping(b"after-idle") == b"after-idle"

        # 2. Mid-header stall: send 10 of 24 bytes and wait past client_timeout.
        # Server MUST fail closed with OECP_ERR_INTEGRITY and close the connection
        # rather than dropping partial bytes and desyncing the stream.
        raw_hdr = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        raw_hdr.settimeout(2.0)
        raw_hdr.connect(os.fspath(sock_path))
        try:
            partial_hdr = encode_header(UdsOpcode.OP_PING, 11, 0, 4)[:10]
            raw_hdr.sendall(partial_hdr)
            reply = recv_frame(raw_hdr)
            assert reply.status_or_flags == int(OECP_ERR_INTEGRITY)
            assert raw_hdr.recv(1) == b""
        finally:
            raw_hdr.close()

        # 3. Mid-payload stall: send full 24-byte header (payload_len=32) + only 8 bytes.
        # Server MUST reply OECP_ERR_INTEGRITY for req_id=42 and close cleanly.
        raw_pay = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        raw_pay.settimeout(2.0)
        raw_pay.connect(os.fspath(sock_path))
        try:
            full_hdr = encode_header(UdsOpcode.OP_PING, 42, 0, 32)
            raw_pay.sendall(full_hdr + b"12345678")
            reply = recv_frame(raw_pay)
            assert reply.req_id == 42
            assert reply.status_or_flags == int(OECP_ERR_INTEGRITY)
            assert raw_pay.recv(1) == b""
        finally:
            raw_pay.close()

        # Server stays completely healthy for fresh clients.
        assert probe_uds_bin(sock_path) is True


@pytest.mark.skipif(not hasattr(socket, "SCM_RIGHTS"), reason="SCM_RIGHTS unavailable")
def test_uds_scm_rights_fd_passing(tmp_path: Path):
    sock_path = tmp_path / "fdpass.sock"
    data_file = tmp_path / "tensor.bin"
    payload = b"OECP-1 zero-copy memfd/file descriptor bytes"
    data_file.write_bytes(payload)

    def handle_export(_frame: UdsFrame) -> tuple[bytes, list[int]]:
        fd = os.open(data_file, os.O_RDONLY)
        return b"fd-attached", [fd]

    with UdsBinServer(sock_path) as srv:
        srv.register(UdsOpcode.OP_STATE_EXPORT, handle_export)
        with UdsBinClient(sock_path) as client:
            reply = client.call(UdsOpcode.OP_STATE_EXPORT, b"layer0")
            assert reply.payload == b"fd-attached"
            assert len(reply.fds) == 1
            rx_fd = reply.fds[0]
            try:
                os.lseek(rx_fd, 0, os.SEEK_SET)
                assert os.read(rx_fd, len(payload)) == payload
            finally:
                os.close(rx_fd)


def test_discover_reflects_real_uds_bin_availability(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(discover, "http_get", lambda *_a, **_kw: {"data": [{"id": "m"}]})
    monkeypatch.setattr(discover, "probe_tokenize", lambda *_: None)
    monkeypatch.setattr(discover, "_gpu_summary", dict)

    caps = discover.build_capabilities("http://127.0.0.1:1", "fake")
    assert caps["transports"]["uds_bin"]["supported"] is True
    assert caps["transports"]["uds_bin"]["version"] == 1
    assert caps["transports"]["uds_bin"]["max_payload_bytes"] == UDS_MAX_PAYLOAD
    assert caps["transports"]["uds_bin"]["mode"] == "0600"

    sock_path = tmp_path / "live.sock"
    with UdsBinServer(sock_path):
        caps_live = discover.build_capabilities(
            "http://127.0.0.1:1",
            "fake",
            declared={"uds_bin_path": str(sock_path)},
        )
        assert caps_live["transports"]["uds_bin"]["supported"] is True
        assert caps_live["transports"]["uds_bin"]["path"] == str(sock_path)
        assert caps_live["transports"]["uds_bin"]["live"] is True


@pytest.mark.parametrize(("reply", "accepted"), [(b"", True), (b"corrupted", False)])
def test_sandrune_ping_ack(tmp_path: Path, monkeypatch, reply, accepted):
    """SandRunes acknowledges OP_PING with an empty payload instead of an echo."""
    monkeypatch.chdir(tmp_path)
    sock = Path("ping.sock")
    with UdsBinServer(sock) as srv:
        srv.register(UdsOpcode.OP_PING, lambda _frame: reply)
        assert probe_uds_bin(sock) is accepted
