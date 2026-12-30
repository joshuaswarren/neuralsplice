"""OECP-1.0 `uds_bin` binary Unix Domain Socket transport binding (SPEC.md section 7.2).

Wire frame format (little-endian, 24-byte fixed header):
    magic "OECP" (u32 / 4 bytes) | version=1 (u16) | opcode (u16) |
    req_id (u64) | status_or_flags (u32) | payload_len (u32)

Security & safety invariants (SPEC.md section 7.2 & section 8):
- Strict 0600 socket permissions created race-free (umask 0177 + chmod 0600 + lstat check).
- Hard bounds before allocation: magic, version, and payload_len <= 64 KiB are validated
  before allocating payload buffers.
- Supports SCM_RIGHTS file-descriptor passing for memfd / dma-buf zero-copy handles.
- Deterministic OECP_ERR_* mapping on every malformed/oversized/unknown frame.
"""

from __future__ import annotations

import array
import contextlib
import os
import socket
import stat
import struct
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

from . import OECP_ABI_VERSION
from .errors import (
    OECP_ERR_CAPACITY,
    OECP_ERR_INTEGRITY,
    OECP_ERR_INTERNAL,
    OECP_ERR_INVALID_ARG,
    OECP_ERR_UNSUPPORTED,
    OECP_OK,
    OecpError,
    OecpStatus,
    raise_for_status,
    status_from_code,
)

UDS_MAGIC = b"OECP"
UDS_HEADER_STRUCT = struct.Struct("<4sHHQII")
UDS_HEADER_SIZE = UDS_HEADER_STRUCT.size  # 24 bytes exact
UDS_MAX_PAYLOAD = 65536  # 64 KiB control/token-step limit (SPEC.md section 7.2)
UDS_SOCKET_MODE = 0o600

_UMASK_LOCK = threading.Lock()


class UdsOpcode(IntEnum):
    """Canonical OECP-1 binary UDS opcodes (shared with oecp/c/oecp.h)."""

    OP_PING = 0x0001
    OP_GET_CAPABILITIES = 0x0002
    OP_SESSION_OPEN = 0x0010
    OP_SESSION_RESET = 0x0011
    OP_SESSION_CLOSE = 0x0012
    OP_PREFILL = 0x0020
    OP_VERIFY_BATCH = 0x0021
    OP_COMMIT_REWIND = 0x0022
    OP_DRAFT = 0x0023
    OP_MANAGED_ROUND = 0x0024
    OP_STATE_DESCRIBE = 0x0030
    OP_STATE_EXPORT = 0x0031
    OP_STATE_IMPORT = 0x0032


@dataclass(frozen=True)
class UdsFrame:
    """Decoded OECP-1 `uds_bin` wire frame."""

    version: int
    opcode: int
    req_id: int
    status_or_flags: int
    payload: bytes
    fds: tuple[int, ...] = ()


def is_uds_bin_available() -> bool:
    """Return True iff AF_UNIX SOCK_STREAM sockets are supported on this host."""
    if not hasattr(socket, "AF_UNIX"):
        return False
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    except OSError:
        return False
    s.close()
    return True


def verify_socket_permissions(path: str | Path) -> None:
    """Verify `path` is a non-symlink Unix domain socket with exact 0600 permissions."""
    p = os.fspath(path)
    try:
        st = os.lstat(p)
    except OSError as exc:
        raise OecpError(OECP_ERR_INVALID_ARG, f"UDS socket unavailable at {p}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise OecpError(OECP_ERR_INTEGRITY, f"refusing symlink UDS path: {p}")
    if not stat.S_ISSOCK(st.st_mode):
        raise OecpError(OECP_ERR_INVALID_ARG, f"path is not a Unix domain socket: {p}")
    mode = stat.S_IMODE(st.st_mode)
    if mode != UDS_SOCKET_MODE:
        raise OecpError(
            OECP_ERR_INTEGRITY,
            f"UDS socket {p} has mode {oct(mode)}; OECP-1 requires 0o600",
        )


def encode_header(
    opcode: int,
    req_id: int,
    status_or_flags: int,
    payload_len: int,
    *,
    version: int = OECP_ABI_VERSION,
    max_payload: int = UDS_MAX_PAYLOAD,
) -> bytes:
    """Pack a validated 24-byte OECP-1 `uds_bin` frame header."""
    if version != OECP_ABI_VERSION:
        raise OecpError(OECP_ERR_INTEGRITY, f"unsupported OECP UDS version: {version}")
    if not 0 <= opcode <= 0xFFFF:
        raise OecpError(OECP_ERR_INVALID_ARG, f"opcode out of u16 range: {opcode}")
    if not 0 <= req_id <= 0xFFFFFFFFFFFFFFFF:
        raise OecpError(OECP_ERR_INVALID_ARG, f"req_id out of u64 range: {req_id}")
    if not 0 <= status_or_flags <= 0xFFFFFFFF:
        raise OecpError(OECP_ERR_INVALID_ARG, f"status_or_flags out of u32 range: {status_or_flags}")
    limit = min(max_payload, UDS_MAX_PAYLOAD) if max_payload > 0 else UDS_MAX_PAYLOAD
    if payload_len < 0:
        raise OecpError(OECP_ERR_INVALID_ARG, f"negative payload_len: {payload_len}")
    if payload_len > limit:
        raise OecpError(
            OECP_ERR_CAPACITY,
            f"frame payload {payload_len} exceeds OECP UDS limit {limit}",
        )
    return UDS_HEADER_STRUCT.pack(UDS_MAGIC, version, opcode, req_id, status_or_flags, payload_len)


def decode_header(
    header: bytes | memoryview,
    *,
    max_payload: int = UDS_MAX_PAYLOAD,
) -> tuple[int, int, int, int, int]:
    """Decode and validate a 24-byte OECP-1 `uds_bin` header before payload allocation.

    Returns ``(version, opcode, req_id, status_or_flags, payload_len)``.
    """
    if len(header) != UDS_HEADER_SIZE:
        raise OecpError(OECP_ERR_INTEGRITY, f"truncated UDS header: expected {UDS_HEADER_SIZE}, got {len(header)}")
    magic, version, opcode, req_id, status_or_flags, payload_len = UDS_HEADER_STRUCT.unpack(header)
    if magic != UDS_MAGIC:
        raise OecpError(OECP_ERR_INTEGRITY, f"bad OECP UDS magic: {magic!r}")
    if version != OECP_ABI_VERSION:
        raise OecpError(OECP_ERR_INTEGRITY, f"unsupported OECP UDS version: {version}")
    limit = min(max_payload, UDS_MAX_PAYLOAD) if max_payload > 0 else UDS_MAX_PAYLOAD
    if payload_len > limit:
        raise OecpError(
            OECP_ERR_CAPACITY,
            f"frame payload {payload_len} exceeds OECP UDS limit {limit}",
        )
    return version, opcode, req_id, status_or_flags, payload_len


def send_frame(
    sock: socket.socket,
    opcode: int,
    req_id: int,
    status_or_flags: int = 0,
    payload: bytes | memoryview | array.array = b"",
    *,
    fds: Sequence[int] = (),
    max_payload: int = UDS_MAX_PAYLOAD,
) -> None:
    """Send one OECP-1 binary frame. Keep mutable payloads stable until it returns."""
    if type(payload) is bytes:  # Subclasses can override len() independently of the buffer.
        size = len(payload)
        contiguous = True
    else:
        if not isinstance(payload, memoryview):
            payload = memoryview(payload)
        size = payload.nbytes
        contiguous = payload.c_contiguous
    header = encode_header(opcode, req_id, status_or_flags, size, max_payload=max_payload)
    body = payload if contiguous else bytes(payload)
    if fds and hasattr(socket, "SCM_RIGHTS"):
        ancillary = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds))]
    elif size < 8192 or not hasattr(sock, "sendmsg"):
        sock.sendall(header + body)
        return
    else:
        ancillary = []
    sent = sock.sendmsg([header, body], ancillary)
    if sent < len(header) + size:
        _send_tail(sock, header, memoryview(body).cast("B"), sent)


def _send_tail(sock: socket.socket, header: bytes, body: memoryview, sent: int) -> None:
    if sent <= 0:
        raise OSError("OECP UDS sendmsg made no progress")
    if sent < len(header):
        sock.sendall(header[sent:])
    sock.sendall(body[max(0, sent - len(header)):])


def _recv_exact(
    sock: socket.socket,
    n: int,
    *,
    accept_fds: bool = False,
    max_fds: int = 8,
    idle_boundary: bool = False,
) -> tuple[bytes, list[int]]:
    """Read exactly `n` bytes from `sock`, collecting any SCM_RIGHTS FDs on the first chunk.

    When `idle_boundary` is True and a socket timeout occurs before any byte of a new
    frame has been read, `TimeoutError` propagates so server loops can re-check stop state.
    Any timeout occurring mid-frame (after >=1 byte has been read, or during payload read)
    closes any received FDs and raises `OecpError(OECP_ERR_INTEGRITY)` so the stream never
    drops partial bytes and desynchronizes.
    """
    if n == 0:
        return b"", []
    buf = bytearray()
    fds: list[int] = []
    use_recvmsg = accept_fds and hasattr(socket, "SCM_RIGHTS") and hasattr(sock, "recvmsg")
    cmsg_len = socket.CMSG_SPACE(max_fds * array.array("i").itemsize) if use_recvmsg else 0

    while len(buf) < n:
        remaining = n - len(buf)
        try:
            if use_recvmsg and not buf:
                chunk, ancdata, _flags, _addr = sock.recvmsg(remaining, cmsg_len)
                for cmsg_level, cmsg_type, cmsg_data in ancdata:
                    if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
                        arr = array.array("i")
                        usable = len(cmsg_data) - (len(cmsg_data) % arr.itemsize)
                        arr.frombytes(cmsg_data[:usable])
                        fds.extend(int(fd) for fd in arr)
            else:
                chunk = sock.recv(remaining)
        except TimeoutError as exc:
            for fd in fds:
                with contextlib.suppress(OSError):
                    os.close(fd)
            if idle_boundary and not buf:
                raise
            raise OecpError(
                OECP_ERR_INTEGRITY,
                f"timed out mid-frame after {len(buf)} of {n} bytes",
            ) from exc
        if not chunk:
            for fd in fds:
                with contextlib.suppress(OSError):
                    os.close(fd)
            if not buf:
                raise EOFError("peer closed connection cleanly")
            raise OecpError(OECP_ERR_INTEGRITY, f"truncated OECP UDS frame: got {len(buf)} of {n} bytes")
        if len(chunk) == n:
            return chunk, fds
        buf.extend(chunk)
    return bytes(buf), fds


def recv_frame(
    sock: socket.socket,
    *,
    max_payload: int = UDS_MAX_PAYLOAD,
    accept_fds: bool = True,
) -> UdsFrame:
    """Receive and validate one OECP-1 `uds_bin` frame.

    Raises EOFError on clean connection close at a frame boundary, or OecpError
    (OECP_ERR_INTEGRITY / OECP_ERR_CAPACITY) on protocol/bounds violations.
    """
    raw_header, fds = _recv_exact(sock, UDS_HEADER_SIZE, accept_fds=accept_fds)
    try:
        version, opcode, req_id, status_or_flags, payload_len = decode_header(
            raw_header,
            max_payload=max_payload,
        )
        payload, extra_fds = _recv_exact(sock, payload_len, accept_fds=False) if payload_len else (b"", [])
        fds.extend(extra_fds)
    except BaseException:
        for fd in fds:
            with contextlib.suppress(OSError):
                os.close(fd)
        raise
    return UdsFrame(
        version=version,
        opcode=opcode,
        req_id=req_id,
        status_or_flags=status_or_flags,
        payload=payload,
        fds=tuple(fds),
    )


def _bind_private_uds(path: Path) -> socket.socket:
    """Create and bind an AF_UNIX socket with race-free 0600 permissions."""
    if not is_uds_bin_available():
        raise OecpError(OECP_ERR_UNSUPPORTED, "AF_UNIX sockets are not supported on this platform")

    p_str = os.fspath(path)
    if path.is_symlink():
        raise OecpError(OECP_ERR_INVALID_ARG, f"refusing to bind symlink path: {p_str}")
    if path.exists():
        st = os.lstat(p_str)
        if not stat.S_ISSOCK(st.st_mode):
            raise OecpError(OECP_ERR_INVALID_ARG, f"refusing to overwrite non-socket file: {p_str}")
        os.unlink(p_str)

    path.parent.mkdir(parents=True, exist_ok=True)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        with _UMASK_LOCK:
            old_umask = os.umask(0o177)
            try:
                srv.bind(p_str)
                os.chmod(p_str, UDS_SOCKET_MODE)
            finally:
                os.umask(old_umask)
        verify_socket_permissions(path)
        srv.listen(32)
        srv.settimeout(0.2)
    except BaseException:
        srv.close()
        with contextlib.suppress(OSError):
            if path.exists() and stat.S_ISSOCK(os.lstat(p_str).st_mode):
                os.unlink(p_str)
        raise
    return srv


HandlerResult = bytes | tuple[bytes, Sequence[int]] | tuple[int | OecpStatus, bytes]
FrameHandler = Callable[[UdsFrame], HandlerResult]


class UdsBinServer:
    """Threaded OECP-1 `uds_bin` server over AF_UNIX SOCK_STREAM (0600 permissions)."""

    def __init__(
        self,
        socket_path: str | Path,
        handlers: dict[int, FrameHandler] | None = None,
        *,
        max_payload: int = UDS_MAX_PAYLOAD,
        client_timeout: float = 5.0,
    ) -> None:
        self.socket_path = Path(socket_path)
        self.max_payload = min(max_payload, UDS_MAX_PAYLOAD)
        self.client_timeout = client_timeout
        self._handlers: dict[int, FrameHandler] = {
            int(UdsOpcode.OP_PING): self._handle_ping,
        }
        if handlers:
            for op, fn in handlers.items():
                self._handlers[int(op)] = fn
        self._sock: socket.socket | None = None
        self._stop_event = threading.Event()
        self._accept_thread: threading.Thread | None = None
        self._client_threads: list[threading.Thread] = []
        self._client_lock = threading.Lock()
        self._active_conns: set[socket.socket] = set()

    @staticmethod
    def _handle_ping(frame: UdsFrame) -> bytes:
        return frame.payload

    def register(self, opcode: int | UdsOpcode, handler: FrameHandler) -> None:
        self._handlers[int(opcode)] = handler

    def start(self) -> UdsBinServer:
        if self._sock is not None:
            return self
        self._stop_event.clear()
        self._sock = _bind_private_uds(self.socket_path)
        self._accept_thread = threading.Thread(
            target=self._accept_loop,
            name="oecp-uds-accept",
            daemon=True,
        )
        self._accept_thread.start()
        return self

    def _accept_loop(self) -> None:
        assert self._sock is not None
        while not self._stop_event.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            conn.settimeout(self.client_timeout)
            with self._client_lock:
                self._active_conns.add(conn)
                t = threading.Thread(target=self._serve_client, args=(conn,), daemon=True)
                self._client_threads.append(t)
                t.start()

    def _dispatch(self, frame: UdsFrame) -> tuple[int, bytes, Sequence[int]]:
        if frame.opcode == 0:
            raise OecpError(OECP_ERR_INVALID_ARG, "opcode 0 is invalid")
        handler = self._handlers.get(frame.opcode)
        if handler is None:
            raise OecpError(OECP_ERR_UNSUPPORTED, f"unsupported OECP UDS opcode: 0x{frame.opcode:04x}")
        result = handler(frame)
        if isinstance(result, bytes):
            return int(OECP_OK), result, ()
        if isinstance(result, tuple) and len(result) == 2:
            first, second = result
            if isinstance(first, bytes):
                return int(OECP_OK), first, second
            status = status_from_code(int(first))
            return int(status), bytes(second), ()
        raise OecpError(OECP_ERR_INTERNAL, "invalid handler return type")

    def _serve_client(self, conn: socket.socket) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    raw_header, fds = _recv_exact(
                        conn,
                        UDS_HEADER_SIZE,
                        accept_fds=True,
                        idle_boundary=True,
                    )
                except TimeoutError:
                    # Only raised when 0 bytes of the next frame were read; safe to poll stop_event.
                    continue
                except EOFError:
                    break
                except OecpError as exc:
                    with contextlib.suppress(OSError):
                        send_frame(conn, 0, 0, int(exc.code), exc.message.encode(), max_payload=self.max_payload)
                    break

                # Extract req_id / opcode best-effort so error replies correlate cleanly.
                parsed_opcode, parsed_req_id = 0, 0
                if len(raw_header) == UDS_HEADER_SIZE:
                    _, _, parsed_opcode, parsed_req_id, _, _ = UDS_HEADER_STRUCT.unpack(raw_header)

                try:
                    version, opcode, req_id, status_or_flags, payload_len = decode_header(
                        raw_header,
                        max_payload=self.max_payload,
                    )
                    payload, _ = (
                        _recv_exact(conn, payload_len, accept_fds=False, idle_boundary=False)
                        if payload_len
                        else (b"", [])
                    )
                except OecpError as exc:
                    for fd in fds:
                        with contextlib.suppress(OSError):
                            os.close(fd)
                    with contextlib.suppress(OSError):
                        send_frame(
                            conn,
                            parsed_opcode,
                            parsed_req_id,
                            int(exc.code),
                            exc.message.encode(),
                            max_payload=self.max_payload,
                        )
                    # Stream is desynced on oversize/corrupt/timed-out frame; close cleanly.
                    break

                frame = UdsFrame(
                    version=version,
                    opcode=opcode,
                    req_id=req_id,
                    status_or_flags=status_or_flags,
                    payload=payload,
                    fds=tuple(fds),
                )
                try:
                    reply_status, reply_payload, reply_fds = self._dispatch(frame)
                    send_frame(
                        conn,
                        frame.opcode,
                        frame.req_id,
                        reply_status,
                        reply_payload,
                        fds=reply_fds,
                        max_payload=self.max_payload,
                    )
                except OecpError as exc:
                    send_frame(
                        conn,
                        frame.opcode,
                        frame.req_id,
                        int(exc.code),
                        exc.message.encode("utf-8"),
                        max_payload=self.max_payload,
                    )
                except Exception as exc:
                    send_frame(
                        conn,
                        frame.opcode,
                        frame.req_id,
                        int(OECP_ERR_INTERNAL),
                        f"internal handler error: {exc}".encode(),
                        max_payload=self.max_payload,
                    )
                finally:
                    for fd in frame.fds:
                        with contextlib.suppress(OSError):
                            os.close(fd)
        except OSError:
            pass
        finally:
            with self._client_lock:
                self._active_conns.discard(conn)
            with contextlib.suppress(OSError):
                conn.close()

    def stop(self) -> None:
        self._stop_event.set()
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.close()
            self._sock = None
        with self._client_lock:
            conns = list(self._active_conns)
            threads = list(self._client_threads)
            self._client_threads.clear()
        for conn in conns:
            with contextlib.suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                conn.close()
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=2.0)
            self._accept_thread = None
        for t in threads:
            t.join(timeout=2.0)
        p_str = os.fspath(self.socket_path)
        with contextlib.suppress(OSError):
            if os.path.exists(p_str) and stat.S_ISSOCK(os.lstat(p_str).st_mode):
                os.unlink(p_str)

    close = stop

    def __enter__(self) -> UdsBinServer:
        return self.start()

    def __exit__(self, *_exc: Any) -> None:
        self.stop()


class UdsBinClient:
    """Blocking OECP-1 `uds_bin` client with strict header, req_id, and status validation."""

    def __init__(
        self,
        socket_path: str | Path,
        *,
        timeout: float = 5.0,
        max_payload: int = UDS_MAX_PAYLOAD,
        require_private_mode: bool = True,
    ) -> None:
        self.socket_path = Path(socket_path)
        self.timeout = timeout
        self.max_payload = min(max_payload, UDS_MAX_PAYLOAD)
        self.require_private_mode = require_private_mode
        self._sock: socket.socket | None = None
        self._next_req_id = 1

    def connect(self) -> UdsBinClient:
        if not is_uds_bin_available():
            raise OecpError(OECP_ERR_UNSUPPORTED, "AF_UNIX sockets are not supported on this platform")
        if self.require_private_mode:
            verify_socket_permissions(self.socket_path)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        try:
            sock.connect(os.fspath(self.socket_path))
        except OSError as exc:
            sock.close()
            raise OecpError(OECP_ERR_INTERNAL, f"failed to connect to {self.socket_path}: {exc}") from exc
        self._sock = sock
        return self

    def close(self) -> None:
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.close()
            self._sock = None

    def __enter__(self) -> UdsBinClient:
        return self.connect()

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def call(
        self,
        opcode: int | UdsOpcode,
        payload: bytes | memoryview = b"",
        *,
        flags: int = 0,
        fds: Sequence[int] = (),
    ) -> UdsFrame:
        if self._sock is None:
            raise OecpError(OECP_ERR_INVALID_ARG, "UdsBinClient is not connected")
        req_id = self._next_req_id
        self._next_req_id += 1
        send_frame(
            self._sock,
            int(opcode),
            req_id,
            flags,
            payload,
            fds=fds,
            max_payload=self.max_payload,
        )
        try:
            reply = recv_frame(self._sock, max_payload=self.max_payload, accept_fds=True)
        except EOFError as exc:
            raise OecpError(OECP_ERR_INTEGRITY, "peer closed UDS connection before reply") from exc
        if reply.req_id != req_id:
            for fd in reply.fds:
                with contextlib.suppress(OSError):
                    os.close(fd)
            raise OecpError(
                OECP_ERR_INTEGRITY,
                f"UDS reply req_id mismatch: expected {req_id}, got {reply.req_id}",
            )
        # Validate status code is in canonical 0..11 range; raise OecpError on non-zero.
        try:
            status = status_from_code(reply.status_or_flags)
        except ValueError as exc:
            for fd in reply.fds:
                with contextlib.suppress(OSError):
                    os.close(fd)
            raise OecpError(
                OECP_ERR_INTEGRITY,
                f"unknown OECP status code in UDS reply: {reply.status_or_flags}",
            ) from exc
        if status != OECP_OK:
            for fd in reply.fds:
                with contextlib.suppress(OSError):
                    os.close(fd)
            msg = reply.payload.decode("utf-8", "replace")
            raise_for_status(int(status), msg)
        return reply

    def ping(self, payload: bytes = b"oecp-ping") -> bytes:
        return self.call(UdsOpcode.OP_PING, payload).payload


def probe_uds_bin(path: str | Path, *, timeout: float = 1.0) -> bool:
    """Return True iff `path` is a live 0600 OECP-1 `uds_bin` endpoint answering OP_PING.

    Accepts either an echoed probe payload (NeuralSplice UdsBinServer) or an
    empty OECP_OK ack payload (SandRunes native llama_oecp_uds_serve).
    """
    if not is_uds_bin_available():
        return False
    try:
        with UdsBinClient(path, timeout=timeout, require_private_mode=True) as client:
            return client.ping(b"probe") in (b"probe", b"")
    except (OecpError, OSError):
        return False
