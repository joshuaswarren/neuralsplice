"""Thin thread-safe binary IPC client for hailo_hub_core (/tmp/hailo-hub.sock)."""
import json
import socket
import struct
import threading

CMD_LIST    = 0
CMD_INFER   = 1
CMD_WHISPER = 2
CMD_LOAD    = 3

REQ_HDR  = struct.Struct("<BHI")
RESP_HDR = struct.Struct("<BII")


class HailoHubError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"hailo-hub error status={status}: {message}")
        self.status = status
        self.message = message


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    if n == 0:
        return b""
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(view[got:])
        if r == 0:
            raise ConnectionError("hailo-hub socket closed unexpectedly")
        got += r
    return bytes(buf)


class HailoHubClient:
    """Thread-local persistent Unix socket client for hailo_hub_core."""

    def __init__(self, sock_path: str = "/tmp/hailo-hub.sock", timeout: float = 60.0):
        self.sock_path = sock_path
        self.timeout = timeout
        self._local = threading.local()

    def _get_sock(self) -> socket.socket:
        s = getattr(self._local, "sock", None)
        if s is None:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(self.timeout)
            s.connect(self.sock_path)
            self._local.sock = s
        return s

    def _drop_sock(self) -> None:
        s = getattr(self._local, "sock", None)
        if s is not None:
            try:
                s.close()
            except OSError:
                pass
            self._local.sock = None

    def _call(self, cmd: int, name: str = "", payload: bytes = b"") -> tuple[bytes, int]:
        name_b = name.encode("utf-8")
        frame = REQ_HDR.pack(cmd, len(name_b), len(payload)) + name_b
        last_err = None
        for attempt in range(2):
            try:
                s = self._get_sock()
                s.sendall(frame)
                if payload:
                    s.sendall(payload)
                hdr = _recv_exact(s, RESP_HDR.size)
                status, out_len, infer_us = RESP_HDR.unpack(hdr)
                data = _recv_exact(s, out_len)
                if status != 0:
                    raise HailoHubError(status, data.decode("utf-8", errors="replace"))
                return data, infer_us
            except (BrokenPipeError, ConnectionResetError, ConnectionError, OSError) as exc:
                self._drop_sock()
                last_err = exc
                if attempt == 1:
                    raise
        raise last_err  # unreachable

    def list_slots(self) -> dict:
        data, _ = self._call(CMD_LIST)
        return json.loads(data.decode("utf-8"))

    def infer(self, slot: str, raw_input: bytes) -> tuple[bytes, int]:
        return self._call(CMD_INFER, slot, raw_input)

    def whisper(self, pcm_f32: bytes, language: str = "en") -> tuple[str, int]:
        data, infer_us = self._call(CMD_WHISPER, language, pcm_f32)
        return data.decode("utf-8", errors="replace"), infer_us

    def load_slot(self, slot: str, hef_path: str, in_fmt: str = "auto", out_fmt: str = "auto") -> dict:
        spec = f"{hef_path}|{in_fmt}|{out_fmt}".encode("utf-8")
        data, _ = self._call(CMD_LOAD, slot, spec)
        return json.loads(data.decode("utf-8"))
