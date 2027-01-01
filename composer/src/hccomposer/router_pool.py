# SPDX-License-Identifier: Apache-2.0
"""Stdlib-only upstream HTTP/1.1 keep-alive pool and chat admission gate for Router.

Targets zero-compile Python door bottlenecks on hybrid Qwen4-35B-A3B workloads
(4K-4 continuous batching, 32K-4 token-budget OOM avoidance, shared-prefix
single-flight warmup, priority scheduling, and keep-alive / TCP_NODELAY /
TCP_QUICKACK latency elimination).
"""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import logging
import select
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
from collections import Counter, OrderedDict, deque
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from hccomposer import egpu_health, host_profile
from hccomposer.egpu_health import DeviceHealth
from hccomposer.system import run_command

BATCHING_CHAT_FAMILIES = frozenset({"omarchy-mlx", "mlx-lm", "mlx-serve", "omlx"})
DEFAULT_BATCH_MAX_INFLIGHT = 4
DEFAULT_BATCH_MAX_INFLIGHT_TOKENS = 81_920
DEFAULT_BATCH_HEALTH_CACHE_S = 2.0
DEFAULT_PREFIX_MIN_CHARS = 1024
DEFAULT_PREFIX_MAX_CHARS = 4096
DEFAULT_PREFIX_WARMUP_WAIT_S = 10.0
DEFAULT_PREFIX_WARM_TTL_S = 300.0
DEFAULT_AIMD_MIN_TOKENS = 16_384
THERMAL_TICK_S = 2.0  # a thermal drop or recovery reaches a busy gate's ceiling within one tick

_PRIORITY_RANKS = {
    "p0": 0,
    "interactive": 0,
    "urgent": 0,
    "high": 0,
    "p1": 1,
    "normal": 2,
    "default": 2,
    "p2": 2,
    "low": 3,
    "p3": 3,
    "batch": 3,
    "background": 3,
    "bg": 3,
}

_OVERLOAD_MARKERS = (
    "generation_failed",
    "out of memory",
    "out_of_device_memory",
    "vk_error_out_of_device_memory",
    "kv cache full",
    "kv_cache_full",
    "insufficient memory",
    "oom",
)

_REUSE_RETRY_ERRORS = (
    http.client.RemoteDisconnected,
    http.client.BadStatusLine,
    ConnectionResetError,
    BrokenPipeError,
    ConnectionAbortedError,
)


def tune_socket(sock: socket.socket | None) -> None:
    """Disable Nagle and re-arm Linux TCP_QUICKACK to kill 40ms keep-alive stalls."""
    if sock is None:
        return
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass
    quickack = getattr(socket, "TCP_QUICKACK", None)
    if quickack is not None:
        try:
            sock.setsockopt(socket.IPPROTO_TCP, quickack, 1)
        except OSError:
            pass


def _socket_looks_alive(sock: socket.socket | None) -> bool:
    """Zero-wait readiness check: an idle HTTP/1.1 keep-alive socket must NOT
    be readable (peer EOF/FIN or unexpected trailing bytes make it readable).
    Uses poll/select(0) rather than sock.recv(MSG_PEEK|MSG_DONTWAIT) because
    CPython's socket timeout wrapper waits in internal_select before recv()."""
    if sock is None:
        return False
    try:
        fd = sock.fileno()
        if fd < 0:
            return False
        poll_cls = getattr(select, "poll", None)
        if poll_cls is not None:
            poller = poll_cls()
            poller.register(fd, select.POLLIN | select.POLLERR | select.POLLHUP)
            return not poller.poll(0)
        readable, _, errored = select.select([sock], [], [sock], 0.0)
        return not readable and not errored
    except (OSError, ValueError):
        return False


class ReplayPrefixResponse:
    """Wraps a response after peeking initial SSE lines so chat_stream.relay
    still observes the exact original byte stream without modifying chat_stream.py."""

    def __init__(self, inner, lines: list[bytes]) -> None:
        self._inner = inner
        self._buf = deque(lines)

    @property
    def status(self) -> int:
        return self._inner.status

    @property
    def reason(self) -> str:
        return self._inner.reason

    @property
    def headers(self):
        return self._inner.headers

    def readline(self, limit: int = -1) -> bytes:
        if self._buf:
            return self._buf.popleft()
        return self._inner.readline(limit)

    def read(self, amt: int | None = None) -> bytes:
        prefix = b""
        if self._buf:
            prefix = b"".join(self._buf)
            self._buf.clear()
        if amt is None:
            return prefix + self._inner.read()
        if len(prefix) >= amt:
            rem = prefix[amt:]
            if rem:
                self._buf.appendleft(rem)
            return prefix[:amt]
        return prefix + self._inner.read(amt - len(prefix))

    def read1(self, amt: int = 65_536) -> bytes:
        """Prompt-block read for the zero-copy SSE relay: replay peeked lines first,
        never more than `amt` bytes, then hand the rest to the pooled response."""
        prefix = b""
        if self._buf:
            prefix = b"".join(self._buf)
            self._buf.clear()
        if len(prefix) >= amt:
            rem = prefix[amt:]
            if rem:
                self._buf.appendleft(rem)
            return prefix[:amt]
        return prefix + self._inner.read1(amt - len(prefix))

    def close(self) -> None:
        self._inner.close()


def peek_first_sse_event(response, max_bytes: int) -> tuple[bytes, list[bytes]]:
    """Read lines of the first SSE event without consuming subsequent events."""
    lines: list[bytes] = []
    total = 0
    while True:
        line = response.readline(max_bytes + 1)
        if not line:
            break
        lines.append(line)
        total += len(line)
        if total > max_bytes:
            break
        if not line.strip():
            if any(chunk.strip() for chunk in lines):
                break
    return b"".join(lines), lines


class PooledResponse:
    """HTTPResponse wrapper that returns healthy HTTP/1.1 sockets to UpstreamHttpPool."""

    def __init__(
        self,
        pool: UpstreamHttpPool,
        key: tuple[str, str, int],
        conn: http.client.HTTPConnection,
        resp: http.client.HTTPResponse,
    ) -> None:
        self._pool = pool
        self._key = key
        self._conn = conn
        self._resp = resp
        self._closed = False
        self._tainted = False

    @property
    def status(self) -> int:
        return self._resp.status

    @property
    def reason(self) -> str:
        return self._resp.reason

    @property
    def headers(self) -> http.client.HTTPMessage:
        return self._resp.headers

    def read(self, amt: int | None = None) -> bytes:
        tune_socket(self._conn.sock)
        try:
            return self._resp.read(amt)
        except Exception:
            self._tainted = True
            raise

    def read1(self, amt: int = 65536) -> bytes:
        tune_socket(self._conn.sock)
        try:
            return self._resp.read1(amt)
        except Exception:
            self._tainted = True
            raise

    def readline(self, limit: int = -1) -> bytes:
        tune_socket(self._conn.sock)
        try:
            return self._resp.readline(limit)
        except Exception:
            self._tainted = True
            raise

    def __iter__(self):
        return self

    def __next__(self) -> bytes:
        line = self.readline()
        if not line:
            raise StopIteration
        return line

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Chunked SSE callers (chat_stream.relay) return right on data: [DONE]\n\n
        # before consuming the final 0\r\n\r\n chunk terminator. Probe non-blocking
        # (short timeout) so completed streams still return their socket to the pool
        # while mid-stream client disconnects close immediately without hanging.
        if (
            not self._tainted
            and not self._resp.will_close
            and not self._resp.isclosed()
            and self._resp.chunked
            and self._resp.chunk_left in (0, None)
            and self._conn.sock is not None
        ):
            old_timeout = self._conn.sock.gettimeout()
            try:
                self._conn.sock.settimeout(0.005)
                if self._resp.read(1):
                    self._tainted = True
            except Exception:
                self._tainted = True
            finally:
                try:
                    if self._conn.sock is not None:
                        self._conn.sock.settimeout(old_timeout)
                except OSError:
                    self._tainted = True
        reusable = (
            not self._tainted
            and not self._resp.will_close
            and self._resp.isclosed()
            and self._conn.sock is not None
        )
        if reusable:
            self._pool._release(self._key, self._conn)
        else:
            try:
                self._resp.close()
            except Exception:
                pass
            try:
                self._conn.close()
            except Exception:
                pass

    def __enter__(self) -> PooledResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self._tainted = True
        self.close()


class _CoalescedSendMixin:
    """Coalesce HTTP/1.1 headers + bytes body into one sendall() call.

    Stdlib HTTPConnection._send_output() always issues two separate sendall()
    calls (headers, then body). On a reused HTTP/1.1 keep-alive socket, that
    two-write pattern triggers 40 ms Linux TCP delayed-ACK stalls against
    servers that have not re-armed TCP_QUICKACK. Coalescing bodies up to
    2 MiB (covering 4K-128K prompts) eliminates the second write and stall.
    """

    _COALESCE_LIMIT = 2 * 1024 * 1024

    def _send_output(self, message_body=None, encode_chunked=False):
        if (
            not encode_chunked
            and isinstance(message_body, (bytes, bytearray, memoryview))
            and len(message_body) <= self._COALESCE_LIMIT
        ):
            self._buffer.extend((b"", b""))
            msg = b"\r\n".join(self._buffer)
            del self._buffer[:]
            self.send(msg + bytes(message_body))
            return
        super()._send_output(message_body=message_body, encode_chunked=encode_chunked)


class _PooledHTTPConnection(_CoalescedSendMixin, http.client.HTTPConnection):
    pass


class _PooledHTTPSConnection(_CoalescedSendMixin, http.client.HTTPSConnection):
    pass


class UpstreamHttpPool:
    """Thread-safe direct HTTP/1.1 keep-alive connection pool (no proxies, no redirects)."""

    def __init__(self, *, max_idle_per_host: int = 16, idle_ttl_s: float = 60.0) -> None:
        self._max_idle = max(1, int(max_idle_per_host))
        self._idle_ttl_s = float(idle_ttl_s)
        self._lock = threading.Lock()
        self._idle: dict[tuple[str, str, int], deque[tuple[http.client.HTTPConnection, float]]] = {}
        self._hits = 0
        self._misses = 0
        self._retries = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            idle = sum(len(bucket) for bucket in self._idle.values())
            return {
                "hits": self._hits,
                "misses": self._misses,
                "retries": self._retries,
                "idle": idle,
            }

    def _acquire(self, key: tuple[str, str, int], timeout_s: float) -> tuple[http.client.HTTPConnection, bool]:
        now = time.monotonic()
        with self._lock:
            bucket = self._idle.get(key)
            while bucket:
                conn, stamp = bucket.pop()
                if now - stamp > self._idle_ttl_s or not _socket_looks_alive(conn.sock):
                    try:
                        conn.close()
                    except Exception:
                        pass
                    continue
                conn.timeout = timeout_s
                if conn.sock is not None:
                    try:
                        conn.sock.settimeout(timeout_s)
                    except OSError:
                        try:
                            conn.close()
                        except Exception:
                            pass
                        continue
                    tune_socket(conn.sock)
                self._hits += 1
                return conn, True
            self._misses += 1
        return self._make_conn(key, timeout_s), False

    @staticmethod
    def _make_conn(key: tuple[str, str, int], timeout_s: float) -> http.client.HTTPConnection:
        scheme, host, port = key
        if scheme == "https":
            return _PooledHTTPSConnection(host, port, timeout=timeout_s)
        if scheme == "http":
            return _PooledHTTPConnection(host, port, timeout=timeout_s)
        raise ValueError(f"unsupported URL scheme {scheme!r}")

    def _release(self, key: tuple[str, str, int], conn: http.client.HTTPConnection) -> None:
        now = time.monotonic()
        with self._lock:
            bucket = self._idle.setdefault(key, deque())
            if len(bucket) >= self._max_idle:
                old, _ = bucket.popleft()
                try:
                    old.close()
                except Exception:
                    pass
            bucket.append((conn, now))

    def request(
        self,
        method: str,
        url: str,
        *,
        body: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_s: float = 30.0,
        raise_for_status: bool = True,
    ) -> PooledResponse:
        parts = urllib.parse.urlsplit(url)
        scheme = parts.scheme.lower()
        host = parts.hostname
        if scheme not in ("http", "https") or not host:
            raise ValueError(f"invalid HTTP(S) URL: {url!r}")
        port = parts.port or (443 if scheme == "https" else 80)
        target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        key = (scheme, host, port)

        req_headers = {"Connection": "keep-alive"}
        if headers:
            req_headers.update(headers)
        if body is not None and "Content-Length" not in req_headers:
            req_headers["Content-Length"] = str(len(body))

        attempt = 0
        while True:
            conn, reused = self._acquire(key, timeout_s)
            try:
                if conn.sock is None:
                    conn.connect()
                tune_socket(conn.sock)
                conn.request(method, target, body=body, headers=req_headers)
                tune_socket(conn.sock)
                resp = conn.getresponse()
                break
            except _REUSE_RETRY_ERRORS:
                try:
                    conn.close()
                except Exception:
                    pass
                if reused and attempt == 0:
                    with self._lock:
                        self._retries += 1
                    attempt += 1
                    continue
                raise
            except Exception:
                try:
                    conn.close()
                except Exception:
                    pass
                raise

        wrapped = PooledResponse(self, key, conn, resp)
        if raise_for_status and resp.status >= 300:
            err_body = b""
            try:
                err_body = wrapped.read(65536)
            except Exception:
                wrapped._tainted = True
            finally:
                wrapped.close()
            raise urllib.error.HTTPError(
                url, resp.status, resp.reason, resp.headers, io.BytesIO(err_body)
            )
        return wrapped

    def close_all(self) -> None:
        with self._lock:
            for bucket in self._idle.values():
                while bucket:
                    conn, _ = bucket.pop()
                    try:
                        conn.close()
                    except Exception:
                        pass
            self._idle.clear()


DEFAULT_HTTP_POOL = UpstreamHttpPool()


def estimate_body_bytes(value: Any, *, _depth: int = 0) -> int:
    """Fast O(structure) UTF-8 byte estimate for request bodies without json.dumps().

    Avoids serializing a 131 KiB - 32 MiB prompt twice just to compute the
    answer timeout. Exact to within ~1-3% for ASCII/UTF-8 chat & completion
    payloads while running ~50-200x faster on 32K prompts.
    """
    if _depth > 32:
        return 64
    if value is None or isinstance(value, bool):
        return 5
    if isinstance(value, int):
        return 6
    if isinstance(value, float):
        return 10
    if isinstance(value, str):
        return len(value) + 2
    if isinstance(value, (list, tuple)):
        if not value:
            return 2
        if isinstance(value[0], int) and not isinstance(value[0], bool):
            # Token-id arrays: fast O(1) estimate (~6 bytes/id on avg, matches json.dumps).
            return 2 + len(value) * 6
        total = 2
        for item in value:
            total += estimate_body_bytes(item, _depth=_depth + 1) + 1
        return total
    if isinstance(value, Mapping):
        total = 2
        for k, v in value.items():
            total += len(str(k)) + 4 + estimate_body_bytes(v, _depth=_depth + 1)
        return total
    return len(str(value)) + 2


def estimate_prompt_tokens(body: Mapping[str, Any]) -> int:
    """Estimate prompt tokens in O(messages) without calling /tokenize or json.dumps()."""
    prompt = body.get("prompt")
    if isinstance(prompt, list):
        return max(1, len(prompt))
    if isinstance(prompt, str):
        return max(1, len(prompt) // 4)
    messages = body.get("messages")
    if not isinstance(messages, list):
        return 1
    chars = 0
    overhead = 0
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        overhead += 8
        content = msg.get("content")
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, Mapping):
                    text = part.get("text")
                    if isinstance(text, str):
                        chars += len(text)
                    elif part.get("type") == "image_url":
                        overhead += 256
        for key in ("tool_calls", "reasoning_content"):
            extra = msg.get(key)
            if isinstance(extra, str):
                chars += len(extra)
            elif extra is not None:
                chars += estimate_body_bytes(extra)
    tools = body.get("tools")
    if tools is not None:
        chars += estimate_body_bytes(tools)
    return max(1, chars // 4 + overhead)


def parse_priority(priority: str | None) -> int:
    """Map X-Darkhorse-Priority header to rank (0=highest, 3=background)."""
    if not priority:
        return 2
    return _PRIORITY_RANKS.get(priority.strip().lower(), 2)


def is_overload_error(status: int | None = None, text: str = "") -> bool:
    """True when an upstream failure signals KV/VRAM overload eligible for AIMD backoff."""
    if status in (429, 500, 503):
        return True
    low = text.lower()
    return any(marker in low for marker in _OVERLOAD_MARKERS)


def prefix_fingerprint(
    body: Mapping[str, Any],
    *,
    min_chars: int = DEFAULT_PREFIX_MIN_CHARS,
    max_chars: int = DEFAULT_PREFIX_MAX_CHARS,
) -> str | None:
    """Deterministic fingerprint of the leading prompt prefix for single-flight warmup.

    Captures the leading system prompt plus the first portion of the first user
    message (or leading prompt string) so requests sharing a long system/repo
    prefix coalesce their cold prefill without colliding unrelated chats.
    """
    pieces: list[str] = []
    total = 0
    prompt = body.get("prompt")
    if isinstance(prompt, str):
        if len(prompt) < min_chars:
            return None
        return hashlib.sha256(prompt[:max_chars].encode("utf-8", "ignore")).hexdigest()[:16]
    messages = body.get("messages")
    if not isinstance(messages, list):
        return None
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role", ""))
        content = msg.get("content")
        text = ""
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text = "".join(
                str(p.get("text", ""))
                for p in content
                if isinstance(p, Mapping) and isinstance(p.get("text"), str)
            )
        if not text:
            continue
        remain = max_chars - total
        if remain <= 0:
            break
        take = text[:remain]
        pieces.append(f"{role}:{take}")
        total += len(take)
        # Stop after the first user turn so a shared system + shared context
        # prefix hits while distinct later turns stay fast.
        if role == "user" and total >= min_chars:
            break
    if total < min_chars:
        return None
    return hashlib.sha256("\n".join(pieces).encode("utf-8", "ignore")).hexdigest()[:16]


class EngineRWLock:
    """Fair readers-writer lock: concurrent chats share, slot-handoffs take exclusive."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._readers = 0
        self._writer = False
        self._waiting_writers = 0

    @contextmanager
    def shared(self):
        with self._cond:
            while self._writer or self._waiting_writers > 0:
                self._cond.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._cond:
                self._readers -= 1
                if self._readers == 0:
                    self._cond.notify_all()

    @contextmanager
    def exclusive(self):
        with self._cond:
            self._waiting_writers += 1
            try:
                while self._writer or self._readers > 0:
                    self._cond.wait()
                self._writer = True
            finally:
                self._waiting_writers -= 1
        try:
            yield
        finally:
            with self._cond:
                self._writer = False
                self._cond.notify_all()


class EgpuThermalError(RuntimeError):
    """A pool device is above the configured limit. No slot was granted."""


GOVERNOR_STATES = frozenset({"nominal", "throttled", "critical"})


class ThermalGovernorCeiling(NamedTuple):
    """Parsed upstream thermal governor state and optional slot ceiling."""

    state: str | None = None
    max_agent_slots: int | None = None


def parse_governor_ceiling(doc: Any) -> ThermalGovernorCeiling | None:
    """Parse omarchy-mlx /health or /v1/models admission payload; ignore malformed fields."""
    if not isinstance(doc, Mapping):
        return None
    raw_state = doc.get("state")
    state = raw_state if isinstance(raw_state, str) and raw_state in GOVERNOR_STATES else None
    raw_slots = doc.get("max_agent_slots")
    slots = raw_slots if type(raw_slots) is int and raw_slots >= 1 else None
    if state is None and slots is None:
        return None
    return ThermalGovernorCeiling(state=state, max_agent_slots=slots)


def parse_models_governor_ceiling(doc: Any, model: str = "") -> ThermalGovernorCeiling | None:
    """Extract the optional `admission` block from an OpenAI `/v1/models` payload."""
    if not isinstance(doc, Mapping):
        return None
    data = doc.get("data")
    if not isinstance(data, list):
        return None
    fallback: ThermalGovernorCeiling | None = None
    for entry in data:
        if not isinstance(entry, Mapping):
            continue
        ceiling = parse_governor_ceiling(entry.get("admission"))
        if ceiling is None:
            continue
        if model and entry.get("id") == model:
            return ceiling
        if fallback is None:
            fallback = ceiling
    return fallback


def effective_slot_ceiling(
    max_inflight: int,
    *,
    host_state: host_profile.ThermalState,
    governor: ThermalGovernorCeiling | None = None,
) -> tuple[int, int]:
    """Combine configured width, host OS thermal state and upstream governor ceiling.

    Returns ``(effective_slots, thermal_throttle_level)`` where level is ``0`` when
    unadjusted, ``1`` when reduced/throttled, and ``2`` when critical.
    """
    cap = max(1, int(max_inflight))
    host_slots = max(1, cap // 2) if host_state == host_profile.ThermalState.throttled else cap
    gov_slots = cap
    critical = False
    if governor is not None:
        if governor.state == "critical":
            gov_slots = 1
            critical = True
        elif governor.max_agent_slots is not None:
            gov_slots = min(cap, max(1, governor.max_agent_slots))
        elif governor.state == "throttled":
            gov_slots = max(1, cap // 2)
    slots = min(host_slots, gov_slots)
    if slots >= cap:
        return cap, 0
    return slots, 2 if critical else 1


def _probe_governor_health(url: str, timeout_s: float) -> ThermalGovernorCeiling | None:
    try:
        with DEFAULT_HTTP_POOL.request(
            "GET", f"{url}/health", timeout_s=timeout_s, raise_for_status=False
        ) as response:
            raw = response.read(65537)
            if response.status == 200 and len(raw) <= 65536:
                return parse_governor_ceiling(json.loads(raw))
    except (OSError, ValueError, http.client.HTTPException, RecursionError):
        pass
    return None


def _worker_health(url: str) -> DeviceHealth:
    try:
        with DEFAULT_HTTP_POOL.request("GET", f"{url}/health", timeout_s=0.25) as response:
            raw = response.read(65537)
            if response.status == 200 and len(raw) <= 65536:
                doc = json.loads(raw)
                if isinstance(doc, dict):
                    return DeviceHealth.from_health(doc)
    except (OSError, ValueError, http.client.HTTPException, RecursionError):
        pass
    return DeviceHealth()


class EgpuWorkers:
    """Shared eGPU occupancy and health, including idle devices, across a router's gates."""

    def __init__(
        self, urls: Mapping[str, str], *, buses: Mapping[str, str] | None = None,
        thermal_threshold: int | None = None,
    ) -> None:
        if thermal_threshold is not None and (type(thermal_threshold) is not int or thermal_threshold < 0):
            raise ValueError("egpu_thermal_threshold must be a non-negative integer")
        self._urls = urls
        self._inflight: Counter[str] = Counter()
        self._lock = threading.Lock()
        self._threshold = thermal_threshold
        self._probe_lock = threading.Lock()
        self._health_until = 0.0
        self.health: dict[str, DeviceHealth] = {}
        # A model alias is not another device. Use the first engine name, never a URL, in reports.
        self._local: dict[str, str] = {}
        self._remote: dict[str, str] = {}
        for name, url in urls.items():
            if buses and name in buses:
                self._local.setdefault(egpu_health.pci_bus(buses[name]), name)
            else:
                self._remote.setdefault(url, name)

    def probe_egpu_pool(self, *, force: bool = True) -> dict[str, DeviceHealth]:
        """Publish one complete sample. No admission or occupancy lock is held during I/O."""
        with self._probe_lock:
            if force or time.monotonic() >= self._health_until:
                local = egpu_health.probe_local_egpus(set(self._local))
                readings = {self._local[bus]: device for bus, device in local.items()}
                readings.update({name: _worker_health(url) for url, name in self._remote.items()})
                self.health = readings
                self._health_until = time.monotonic() + THERMAL_TICK_S
            return self.health.copy()

    def refresh_health(self, *, force: bool = False) -> None:
        if self._threshold is not None and self._urls:
            self.probe_egpu_pool(force=force)

    @property
    def rejection(self) -> str | None:
        return egpu_health.thermal_rejection(self.health, self._threshold)

    def acquire(self, engine: str) -> int:
        with self._lock:
            if engine in self._urls:
                self._inflight[self._urls[engine]] += 1
            return len(self._inflight)

    def release(self, engine: str) -> None:
        if engine in self._urls:
            url = self._urls[engine]
            with self._lock:
                self._inflight[url] -= 1
                if not self._inflight[url]:
                    del self._inflight[url]

    @property
    def active(self) -> int:
        with self._lock:
            return len(self._inflight)


class SlotAdmission(NamedTuple):
    """Snapshot at grant time. Only a thermally halved ceiling reports level 1."""

    active_egpu_workers: int
    thermal_throttle_level: int = 0

    def emit(self, engine: str) -> None:
        # One JSON line, outside the admission lock. Never log the prompt or worker URL.
        event = {"event": "agent_slot_admission", "engine": engine, **self._asdict()}
        try:
            if sys.stderr is not None:
                sys.stderr.write(json.dumps(event) + "\n")
        except (OSError, ValueError):
            pass  # A closed telemetry stream must not strand a granted slot.


@dataclass
class _Waiter:
    seq: int
    priority: int
    tokens: int
    enqueued_at: float
    event: threading.Event = field(default_factory=threading.Event)
    admission: SlotAdmission | None = None
    rejection: str | None = None
    cancelled: bool = False


class _Lease:
    """Admitted slot on a ChatAdmissionGate; must be released when the stream ends."""

    def __init__(self, gate: ChatAdmissionGate, tokens: int, prefix_key: str | None, is_leader: bool) -> None:
        self._gate = gate
        self.tokens = tokens
        self.prefix_key = prefix_key
        self._is_leader = is_leader
        self._warmed = False
        self._released = False

    def mark_warm(self) -> None:
        if self._is_leader and not self._warmed:
            self._warmed = True
            self._gate._finish_prefix_warmup(self.prefix_key, ok=True)

    def release(self, *, overload: bool = False, ok: bool = True) -> None:
        if self._released:
            return
        self._released = True
        if self._is_leader and not self._warmed:
            self._warmed = True
            self._gate._finish_prefix_warmup(self.prefix_key, ok=ok and not overload)
        self._gate._release(self.tokens, overload=overload, ok=ok)


class ChatAdmissionGate:
    """Per-engine continuous-batching admission gate for hybrid 4K-4 / 32K-4 chats.

    - Bounds concurrent requests (`max_inflight`) and active prompt tokens
      (`max_inflight_tokens`, default 81,920 to stay below the 80K KV cliff so
      4K/4 batches 4-wide while 32K/4 runs 2 active + 2 queued with 0 OOMs).
    - Halves concurrent slots on OS thermal pressure or high CPU/GPU temperatures without revoking live leases, and
      re-reads that ceiling every `THERMAL_TICK_S` while chats are active or waiting, so a drop
      reaches the gate within one tick whether or not another chat arrives.
    - An idle gate admits a solo request over budget, but never bypasses an eGPU thermal rejection.
    - Schedules queued waiters by `(priority, aged_sjf_tokens, seq)`.
    - Coalesces cold shared-prefix stampedes via single-flight warmup.
    - Applies AIMD token-budget backoff on upstream overload (`generation_failed`/500/503).
    """

    def __init__(
        self,
        *,
        max_inflight: int = DEFAULT_BATCH_MAX_INFLIGHT,
        max_inflight_tokens: int = DEFAULT_BATCH_MAX_INFLIGHT_TOKENS,
        prefix_warmup: bool = True,
        prefix_warmup_wait_s: float = DEFAULT_PREFIX_WARMUP_WAIT_S,
        prefix_warm_ttl_s: float = DEFAULT_PREFIX_WARM_TTL_S,
        aimd_min_tokens: int = DEFAULT_AIMD_MIN_TOKENS,
        age_boost_s: float = 5.0,
        engine: str = "",
        egpu_workers: EgpuWorkers | None = None,
        governor_url: str | None = None,
        poll_governor: bool | None = None,
    ) -> None:
        self._engine = engine
        self._egpu_workers = egpu_workers if egpu_workers is not None else EgpuWorkers({})
        self._governor_url = governor_url.rstrip("/") if governor_url else None
        self._poll_governor = (
            bool(self._governor_url) if poll_governor is None else bool(poll_governor and self._governor_url)
        )
        self.max_inflight = max(1, int(max_inflight))
        self.max_inflight_tokens = max(0, int(max_inflight_tokens))
        self.effective_token_budget = self.max_inflight_tokens
        self.aimd_min_tokens = min(self.max_inflight_tokens, max(1, int(aimd_min_tokens))) if self.max_inflight_tokens else 0
        self.prefix_warmup = bool(prefix_warmup)
        self.prefix_warmup_wait_s = float(prefix_warmup_wait_s)
        self.prefix_warm_ttl_s = float(prefix_warm_ttl_s)
        self.age_boost_s = float(age_boost_s)

        self._lock = threading.Lock()
        self._thermal_lock = threading.Lock()
        self._thermal_until = 0.0
        self._host_state = host_profile.ThermalState.unknown
        self._governor_ceiling: ThermalGovernorCeiling | None = None
        self._slot_limit = self.max_inflight
        self._throttle_level = 0
        self._ticker: threading.Thread | None = None
        self._ticker_wake = threading.Event()
        self._active_inflight = 0
        self._active_tokens = 0
        self._seq = 0
        self._waiters: list[_Waiter] = []
        self._clean_streak = 0

        # Prefix single-flight state
        self._warm_prefixes: OrderedDict[str, float] = OrderedDict()
        self._warming_prefixes: dict[str, threading.Event] = {}

        # Metrics
        self.peak_active = 0
        self.admitted_total = 0
        self.queued_total = 0
        self.prefix_waits_total = 0
        self.aimd_clamps_total = 0
        self.retries_total = 0

    def _apply_ceiling_locked(self) -> tuple[int, int]:
        prev = self._slot_limit
        slots, level = effective_slot_ceiling(
            self.max_inflight, host_state=self._host_state, governor=self._governor_ceiling
        )
        self._slot_limit = slots
        self._throttle_level = level
        if slots > prev:
            self._dispatch_waiters_locked()
        return prev, slots

    def observe_governor(self, ceiling: ThermalGovernorCeiling | None) -> None:
        """Apply an observed upstream governor ceiling (e.g. from /v1/models admission)."""
        with self._lock:
            self._governor_ceiling = ceiling
            if ceiling is not None and self._governor_url:
                self._poll_governor = True
            prev, slots = self._apply_ceiling_locked()
        if slots < prev:
            logging.getLogger(__name__).warning("Thermal throttling: reducing chat slots from %d to %d",
                                                prev, slots)

    def _refresh_thermal_limit(self, *, force: bool = False) -> None:
        self._egpu_workers.refresh_health(force=force)
        # A pool veto is independent of the host's softer half-cap, including on single-slot gates.
        if self._egpu_workers.rejection:
            with self._lock:
                self._dispatch_waiters_locked()
            return
        # Share a bounded OS + governor probe across a burst, outside the admission lock.
        with self._thermal_lock:
            if self.max_inflight == 1 or (not force and time.monotonic() < self._thermal_until):
                return
            deadline = time.monotonic() + 0.25

            def run(argv: Sequence[str]) -> str:
                remaining = deadline - time.monotonic()
                return run_command(argv, timeout=remaining) if remaining > 0 else ""

            poll_url = self._governor_url if self._poll_governor else None
            gov: ThermalGovernorCeiling | None = None
            if poll_url:
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    gov = _probe_governor_health(poll_url, min(0.1, remaining))
            state = host_profile.thermal_state(run=run, cpu_limit_c=90, gpu_limit_c=egpu_health.GPU_LIMIT_C)
            self._thermal_until = time.monotonic() + THERMAL_TICK_S
            with self._lock:
                self._host_state = state
                if poll_url and gov is not None:
                    self._governor_ceiling = gov
                prev, slots = self._apply_ceiling_locked()
        if slots < prev:
            logging.getLogger(__name__).warning("Thermal throttling: reducing chat slots from %d to %d",
                                                prev, slots)

    def tick(self) -> None:
        """One thermal tick: recheck live signals even when an admission just read them, so a
        drop or a recovery reaches the ceiling within one tick whatever the traffic."""
        self._refresh_thermal_limit(force=True)

    def _start_ticker_locked(self) -> None:
        """Under the admission lock: the first chat through a multi-slot gate starts its tick."""
        if self._ticker is None and self.max_inflight > 1:
            self._ticker = threading.Thread(target=self._run_ticker, name="chat-thermal-tick", daemon=True)
            self._ticker.start()

    def _run_ticker(self) -> None:
        """Tick while chats are active or waiting, then exit: an idle gate is never probed."""
        try:
            while True:
                # Event.wait rather than time.sleep: a test that replaces this module's clock
                # must not turn the tick into a spin.
                self._ticker_wake.wait(THERMAL_TICK_S)
                with self._lock:
                    if self._active_inflight == 0 and not self._waiters:
                        self._ticker = None  # the next acquire must see the vacancy at unlock
                        return
                self.tick()
        except BaseException:
            with self._lock:
                self._ticker = None
                if self._active_inflight or self._waiters:
                    self._start_ticker_locked()
            raise

    def _can_admit(self, tokens: int) -> bool:
        if self._active_inflight >= self._slot_limit:
            return False
        if self._active_inflight == 0:
            return True  # Solo request always admits even if larger than budget.
        if self.effective_token_budget <= 0:
            return True
        return self._active_tokens + tokens <= self.effective_token_budget

    def _waiter_key(self, waiter: _Waiter, now: float) -> tuple[int, int, int]:
        waited = max(0.0, now - waiter.enqueued_at)
        # Anti-starvation: after waiting age_boost_s, promote effective priority
        # by 1 rank per window so queued 32K jobs never starve behind 4K jobs.
        boost = int(waited / self.age_boost_s) if self.age_boost_s > 0 else 0
        eff_priority = max(0, waiter.priority - boost)
        return (eff_priority, waiter.tokens, waiter.seq)

    def _admit_locked(self, tokens: int) -> SlotAdmission:
        self._active_inflight += 1
        self._active_tokens += tokens
        self.peak_active = max(self.peak_active, self._active_inflight)
        self.admitted_total += 1
        return SlotAdmission(self._egpu_workers.acquire(self._engine), self._throttle_level)

    def _dispatch_waiters_locked(self) -> None:
        if not self._waiters:
            return
        now = time.monotonic()
        self._waiters.sort(key=lambda w: self._waiter_key(w, now))
        kept: list[_Waiter] = []
        for waiter in self._waiters:
            if waiter.cancelled:
                continue
            if reason := self._egpu_workers.rejection:
                waiter.rejection = reason
                waiter.event.set()
            elif self._can_admit(waiter.tokens):
                waiter.admission = self._admit_locked(waiter.tokens)
                waiter.event.set()
            else:
                kept.append(waiter)
        self._waiters = kept

    def _wait_prefix_if_cold(self, prefix_key: str | None) -> bool:
        """Returns True if this caller is the cold-prefix warmup leader."""
        if not self.prefix_warmup or not prefix_key:
            return False
        while True:
            with self._lock:
                now = time.monotonic()
                warm_until = self._warm_prefixes.get(prefix_key)
                if warm_until is not None:
                    if warm_until > now:
                        self._warm_prefixes.move_to_end(prefix_key)
                        return False
                    del self._warm_prefixes[prefix_key]
                leader_ev = self._warming_prefixes.get(prefix_key)
                if leader_ev is None:
                    self._warming_prefixes[prefix_key] = threading.Event()
                    return True
                self.prefix_waits_total += 1
            # Wait outside lock for leader's first response byte / completion.
            if not leader_ev.wait(timeout=self.prefix_warmup_wait_s):
                return False

    def _finish_prefix_warmup(self, prefix_key: str | None, *, ok: bool) -> None:
        if not prefix_key:
            return
        with self._lock:
            ev = self._warming_prefixes.pop(prefix_key, None)
            if ok:
                self._warm_prefixes[prefix_key] = time.monotonic() + self.prefix_warm_ttl_s
                self._warm_prefixes.move_to_end(prefix_key)
                while len(self._warm_prefixes) > 256:
                    self._warm_prefixes.popitem(last=False)
            if ev is not None:
                ev.set()

    def acquire(
        self,
        tokens: int,
        *,
        priority: int = 2,
        prefix_key: str | None = None,
        timeout_s: float | None = None,
    ) -> _Lease:
        """Wait for prefix warmup (if follower) and token/inflight admission."""
        is_leader = self._wait_prefix_if_cold(prefix_key)
        try:
            admission = self._acquire_slot(tokens, priority, timeout_s)
        except BaseException:
            if is_leader:
                self._finish_prefix_warmup(prefix_key, ok=False)
            raise
        admission.emit(self._engine)
        return _Lease(self, tokens, prefix_key, is_leader)

    def _acquire_slot(self, tokens: int, priority: int, timeout_s: float | None) -> SlotAdmission:
        self._refresh_thermal_limit()
        with self._lock:
            if reason := self._egpu_workers.rejection:
                raise EgpuThermalError(reason)
            self._start_ticker_locked()
            if not self._waiters and self._can_admit(tokens):
                return self._admit_locked(tokens)
            self._seq += 1
            self.queued_total += 1
            waiter = _Waiter(seq=self._seq, priority=priority, tokens=tokens, enqueued_at=time.monotonic())
            self._waiters.append(waiter)
        ok = waiter.event.wait(timeout=timeout_s)
        with self._lock:
            if waiter.admission is not None:
                return waiter.admission
            if waiter.rejection is not None:
                raise EgpuThermalError(waiter.rejection)
            waiter.cancelled = True
            if waiter in self._waiters:
                self._waiters.remove(waiter)
        if not ok:
            raise TimeoutError("chat admission queue timed out")
        raise RuntimeError("chat admission cancelled")

    def _release(self, tokens: int, *, overload: bool = False, ok: bool = True) -> None:
        with self._lock:
            self._egpu_workers.release(self._engine)
            self._active_inflight = max(0, self._active_inflight - 1)
            self._active_tokens = max(0, self._active_tokens - tokens)
            if overload and self.max_inflight_tokens > 0:
                self._clean_streak = 0
                new_budget = max(self.aimd_min_tokens, self.effective_token_budget // 2)
                if new_budget < self.effective_token_budget:
                    self.effective_token_budget = new_budget
                self.aimd_clamps_total += 1
            elif ok and self.max_inflight_tokens > 0 and self.effective_token_budget < self.max_inflight_tokens:
                self._clean_streak += 1
                if self._clean_streak >= 4:
                    self._clean_streak = 0
                    self.effective_token_budget = min(
                        self.max_inflight_tokens,
                        self.effective_token_budget + 4096,
                    )
            if not self._waiters:
                return
        self._refresh_thermal_limit()
        with self._lock:
            self._dispatch_waiters_locked()

    @contextmanager
    def admit(
        self,
        tokens: int,
        *,
        priority: int = 2,
        prefix_key: str | None = None,
        timeout_s: float | None = None,
    ):
        lease = self.acquire(tokens, priority=priority, prefix_key=prefix_key, timeout_s=timeout_s)
        ok = False
        try:
            yield lease
            ok = True
        finally:
            lease.release(ok=ok)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "max_inflight": self.max_inflight,
                "effective_max_inflight": self._slot_limit,
                "active_egpu_workers": self._egpu_workers.active,
                "thermal_throttle_level": self._throttle_level,
                "max_inflight_tokens": self.max_inflight_tokens,
                "effective_token_budget": self.effective_token_budget,
                "active_inflight": self._active_inflight,
                "active_tokens": self._active_tokens,
                "peak_active": self.peak_active,
                "queued": len(self._waiters),
                "admitted_total": self.admitted_total,
                "queued_total": self.queued_total,
                "prefix_waits_total": self.prefix_waits_total,
                "aimd_clamps_total": self.aimd_clamps_total,
                "retries_total": self.retries_total,
            }
