# SPDX-License-Identifier: Apache-2.0
"""Tests for Composer HTTP/1.1 keep-alive pooling and batching chat admission.

Verifies zero-compile Python door optimizations for hybrid MLX models
(Qwen4-35B-A3B 4K-4 and 32K-4):
- UpstreamHttpPool HTTP/1.1 keep-alive socket reuse (JSON + chunked SSE),
  stale-socket recovery, and no-redirect safety.
- Continuous batching concurrency (4K-4 -> 4-way active vs legacy serial 1).
- 32K-4 token-budget gating (80K KV cliff -> max 2 active, 4/4 succeed).
- AIMD overload backoff + pre-commit retry on 503 / SSE generation_failed.
- X-Darkhorse-Priority preemption over queued 32K background work.
- Single-flight cold shared-prefix warmup coalescing.
- Health probe TTL caching + immediate invalidation on 5xx/transport error.
- EngineRWLock exclusive safety vs concurrent shared chats.
"""

from __future__ import annotations

import email.message
import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from hccomposer import chat_stream, host_profile, router_pool
from hccomposer import router as router_module
from hccomposer.egpu_health import DeviceHealth
from hccomposer.host_profile import thermal_state
from hccomposer.router import load_router, make_server
from hccomposer.router_pool import (
    DEFAULT_HTTP_POOL,
    ChatAdmissionGate,
    EngineRWLock,
    ReplayPrefixResponse,
    UpstreamHttpPool,
    estimate_body_bytes,
    peek_first_sse_event,
)

MODEL = "qwen4-35b-a3b"


@pytest.fixture(autouse=True)
def thermal_probe(monkeypatch):
    probe = Mock(return_value=host_profile.ThermalState.nominal)
    monkeypatch.setattr(host_profile, "thermal_state", probe)
    return probe


def _sse_chunk(delta: dict[str, Any], finish: str | None = None) -> bytes:
    payload = {
        "id": "chatcmpl-batch",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(payload)}\n\n".encode()


def _write_chunked(handler: BaseHTTPRequestHandler, data: bytes) -> None:
    if not data:
        return
    handler.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
    handler.wfile.flush()


def _start_server(stack: ExitStack, handler_cls: type[BaseHTTPRequestHandler]) -> str:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    # ExitStack runs LIFO: shutdown -> server_close -> thread.join.
    stack.callback(thread.join, 2.0)
    stack.callback(server.server_close)
    stack.callback(server.shutdown)
    return f"http://127.0.0.1:{server.server_address[1]}"


def _make_route(tmp_path: Path, upstream_url: str, *, engine_extra: dict[str, Any] | None = None) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "plan.json").write_text(json.dumps({
        "model": {"n_layers": 40, "n_heads": 32, "n_kv_heads": 4, "head_dim": 128, "kv_bytes_per_elem": 2},
        "engines": {"apple": {"prefill_s": [0, 0.002, 0], "decode_s": [0.02, 0]}},
        "links": {},
        "modes": [{"type": "single", "engine": "apple"}],
    }), encoding="utf-8")
    (tmp_path / "ledger").mkdir(exist_ok=True)
    engine_spec: dict[str, Any] = {"url": upstream_url, "model": MODEL}
    if engine_extra:
        engine_spec.update(engine_extra)
    route = tmp_path / "route.json"
    route.write_text(json.dumps({
        "plan": "plan.json",
        "ledger": "ledger",
        "engines": {"apple": engine_spec},
    }), encoding="utf-8")
    return route


def _post_chat(
    base_url: str,
    body: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes]:
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers=req_headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


class _SseStreamStub:
    """One-buffer inner response so readline()/read1() share consumed bytes."""

    def __init__(self, body: bytes) -> None:
        self._buf = bytearray(body)
        self.read1_calls = 0
        self.closed = False
        self.status = 200
        self.reason = "OK"
        self.headers = email.message.Message()
        self.headers["Content-Type"] = "text/event-stream"

    def readline(self, limit: int = -1) -> bytes:
        newline = self._buf.find(b"\n")
        end = len(self._buf) if newline < 0 else newline + 1
        if limit >= 0:
            end = min(end, limit)
        line = bytes(self._buf[:end])
        del self._buf[:end]
        return line

    def read1(self, amt: int = 65_536) -> bytes:
        self.read1_calls += 1
        out = bytes(self._buf[:amt])
        del self._buf[:amt]
        return out

    def read(self, amt: int | None = None) -> bytes:
        out = bytes(self._buf) if amt is None else bytes(self._buf[:amt])
        del self._buf[:len(out)]
        return out

    def close(self) -> None:
        self.closed = True


def test_cross_family_parity_replay_prefix_response_read1_replays_peeked_event_through_relay():
    """The gated SSE path peeks the first event, then the zero-copy relay reads in
    prompt blocks via read1(): ReplayPrefixResponse must replay the peeked lines
    first and then delegate, so chat_stream.relay observes the exact byte stream."""
    body = b"".join([
        _sse_chunk({"content": "ok"}),
        _sse_chunk({}, "stop") + b"data: [DONE]\n\n",
    ])
    inner = _SseStreamStub(body)
    raw_first, first_lines = peek_first_sse_event(inner, chat_stream.MAX_REPLY)
    assert raw_first == _sse_chunk({"content": "ok"})

    replay = ReplayPrefixResponse(inner, first_lines)
    events = [bytes(part) for part in chat_stream.relay(replay, MODEL)]
    assert b"".join(events) == body


def test_cross_family_parity_replay_prefix_response_read1_is_bounded_and_replays_before_inner():
    """read1() returns at most `amt` bytes: while the peeked prefix lasts it never
    touches the inner response; the remainder is pushed back; after it drains,
    reads delegate and EOF surfaces as b''."""
    body = _sse_chunk({"content": "ok"}) + _sse_chunk({}, "stop") + b"data: [DONE]\n\n"
    inner = _SseStreamStub(body)
    _, first_lines = peek_first_sse_event(inner, chat_stream.MAX_REPLY)
    prefix_len = len(b"".join(first_lines))
    replay = ReplayPrefixResponse(inner, first_lines)

    assert replay.read1(5) == body[:5]
    assert inner.read1_calls == 0  # served entirely from the replay buffer
    assert replay.read1(prefix_len - 5) == body[5:prefix_len]
    assert inner.read1_calls == 0

    assert replay.read1(65_536) == body[prefix_len:]
    assert inner.read1_calls == 1  # drained: delegated the rest to the inner read
    assert replay.read1(65_536) == b""  # EOF
    assert inner.read1_calls == 2


def test_http_pool_reuses_keepalive_connections_for_json_and_chunked_sse():
    conns = set()
    lock = threading.Lock()

    class KeepAliveServer(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _track(self):
            with lock:
                conns.add(self.connection.fileno())

        def do_GET(self):
            self._track()
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/ok")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            payload = b'{"data": []}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            self._track()
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n else b"{}"
            req = json.loads(raw)
            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                _write_chunked(self, _sse_chunk({"content": "hi"}))
                _write_chunked(self, _sse_chunk({}, "stop") + b"data: [DONE]\n\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                return
            payload = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with ExitStack() as stack:
        url = _start_server(stack, KeepAliveServer)
        pool = UpstreamHttpPool()
        stack.callback(pool.close_all)

        # 20 sequential JSON requests reuse 1 socket.
        for _ in range(20):
            with pool.request("GET", f"{url}/v1/models", timeout_s=5.0) as resp:
                assert resp.status == 200
                assert json.loads(resp.read()) == {"data": []}
        assert len(conns) == 1
        assert pool.stats()["hits"] == 19

        # Chunked SSE ending right after [DONE] also returns socket to the pool.
        for _ in range(5):
            with pool.request(
                "POST",
                f"{url}/v1/chat/completions",
                body=b'{"stream": true}',
                headers={"Content-Type": "application/json"},
                timeout_s=5.0,
            ) as resp:
                while True:
                    line = resp.readline()
                    if not line or line.strip() == b"data: [DONE]":
                        if line:
                            resp.readline()  # blank line after [DONE]
                        break
        assert len(conns) == 1
        assert pool.stats()["hits"] == 24

        # Redirects are never followed.
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            pool.request("GET", f"{url}/redirect", timeout_s=5.0)
        assert exc_info.value.code == 302


def test_http_pool_recovers_transparently_from_server_closed_idle_socket():
    requests_seen = 0

    class CloseAfterFirstServer(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            nonlocal requests_seen
            requests_seen += 1
            payload = json.dumps({"n": requests_seen}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()
            if requests_seen == 1:
                # Server drops the keep-alive socket right after responding
                # without advertising Connection: close (simulates idle reap).
                self.close_connection = True

    with ExitStack() as stack:
        url = _start_server(stack, CloseAfterFirstServer)
        pool = UpstreamHttpPool()
        stack.callback(pool.close_all)

        with pool.request("GET", f"{url}/v1/models", timeout_s=5.0) as r1:
            assert json.loads(r1.read())["n"] == 1
        time.sleep(0.05)  # let server close the first socket
        with pool.request("GET", f"{url}/v1/models", timeout_s=5.0) as r2:
            assert json.loads(r2.read())["n"] == 2


def test_estimate_body_bytes_avoids_second_json_dumps():
    big_text = "x" * 131_072
    body = {"model": MODEL, "messages": [{"role": "user", "content": big_text}]}
    est = estimate_body_bytes(body)
    exact = len(json.dumps(body).encode())
    assert 0.8 * exact <= est <= 1.2 * exact


def test_4k_4_concurrent_batching_runs_all_four_in_parallel(tmp_path: Path):
    """family='omarchy-mlx' auto-enables batching (max_inflight=4) instead of 1-at-a-time lock."""
    state = {"active": 0, "peak": 0, "health_hits": 0}
    lock = threading.Lock()
    all_four = threading.Barrier(4, timeout=5.0)

    class Batch4Engine(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            with lock:
                state["health_hits"] += 1
            payload = b'{"data": [{"id": "qwen4-35b-a3b"}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(n)
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            try:
                all_four.wait()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                _write_chunked(self, _sse_chunk({"content": "ok"}))
                _write_chunked(self, _sse_chunk({}, "stop") + b"data: [DONE]\n\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            finally:
                with lock:
                    state["active"] -= 1

    with ExitStack() as stack:
        upstream = _start_server(stack, Batch4Engine)
        route = _make_route(tmp_path, upstream, engine_extra={"family": "omarchy-mlx"})
        router = load_router(route)
        assert router.endpoints["apple"].max_inflight == 4
        assert router.endpoints["apple"].max_inflight_tokens == 81_920
        assert router.endpoints["apple"].health_cache_s == 2.0

        server = make_server(router, "127.0.0.1", 0)
        server.daemon_threads = True
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        stack.callback(t.join, 2.0)
        stack.callback(server.server_close)
        stack.callback(server.shutdown)
        door = f"http://127.0.0.1:{server.server_address[1]}"

        results: list[tuple[int, bytes]] = []
        res_lock = threading.Lock()

        def worker(i: int):
            # Unique 4K-ish prompts (no shared prefix warmup coalescing).
            prompt = f"req-{i}-" + ("abcd" * 4000)
            out = _post_chat(door, {
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "stream": True,
            })
            with res_lock:
                results.append(out)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=10)

        assert len(results) == 4
        assert all(status == 200 and b"[DONE]" in data for status, data in results)
        # Barrier passed -> all 4 genuinely ran concurrently through the door!
        assert state["peak"] == 4
        assert state["health_hits"] == 1
        assert router.metrics()["chat_admission"]["apple"]["peak_active"] == 4


def test_32k_4_token_budget_gates_kv_cliff_and_aimd_recovers_overload(tmp_path: Path):
    """32K-4 against an 80K KV-cliff engine gates to <=2 concurrent (4/4 ok);
    against a tighter 48K cliff, AIMD clamps and pre-commit retries all 4 to 200."""
    for cliff_tokens, expect_retries in ((80_000, False), (48_000, True)):
        state = {"active_tokens": 0, "peak_active": 0, "active": 0, "overloads": 0}
        lock = threading.Lock()

        class CliffEngine(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                payload = b'{"data": [{"id": "qwen4-35b-a3b"}]}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n)
                est_toks = max(1, n // 4)
                with lock:
                    if state["active_tokens"] + est_toks > cliff_tokens:
                        state["overloads"] += 1
                        overloaded = True
                    else:
                        overloaded = False
                        state["active"] += 1
                        state["active_tokens"] += est_toks
                        state["peak_active"] = max(state["peak_active"], state["active"])
                if overloaded:
                    # Emit pre-commit SSE generation_failed error on tight cliff.
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    _write_chunked(
                        self,
                        b'data: {"error": {"message": "generation_failed: kv_cache exhausted"}}\n\n',
                    )
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                    return
                try:
                    time.sleep(0.08)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    _write_chunked(self, _sse_chunk({"content": "ok"}))
                    _write_chunked(self, _sse_chunk({}, "stop") + b"data: [DONE]\n\n")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                finally:
                    with lock:
                        state["active"] -= 1
                        state["active_tokens"] -= est_toks

        with ExitStack() as stack:
            upstream = _start_server(stack, CliffEngine)
            case_dir = tmp_path / f"cliff-{cliff_tokens}"
            case_dir.mkdir(parents=True, exist_ok=True)
            route = _make_route(
                case_dir,
                upstream,
                engine_extra={
                    "family": "omarchy-mlx",
                    "max_inflight": 4,
                    "max_inflight_tokens": 81_920,
                    "prefix_warmup": False,
                },
            )
            router = load_router(route)
            server = make_server(router, "127.0.0.1", 0)
            stack.callback(server.shutdown)
            stack.callback(server.server_close)
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            stack.callback(t.join, 2.0)
            door = f"http://127.0.0.1:{server.server_address[1]}"

            results: list[tuple[int, bytes]] = []
            rlock = threading.Lock()

            def run_one(i: int):
                # ~32K tokens (~131 KB) each, unique prefix so warmup doesn't hide concurrency.
                text = f"chat-{i}-" + ("w" * 131_072)
                res = _post_chat(door, {
                    "model": MODEL,
                    "messages": [{"role": "user", "content": text}],
                    "stream": True,
                })
                with rlock:
                    results.append(res)

            threads = [threading.Thread(target=run_one, args=(i,)) for i in range(4)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=15)

            assert len(results) == 4
            assert all(status == 200 and b"[DONE]" in data for status, data in results)
            if not expect_retries:
                assert state["overloads"] == 0
                assert state["peak_active"] <= 2
            else:
                assert state["overloads"] >= 1
                assert router.metrics()["chat_admission"]["apple"]["aimd_clamps_total"] >= 1
                assert router.metrics()["chat_admission"]["apple"]["retries_total"] >= 1


def test_single_flight_prefix_warmup_coalesces_cold_32k_siblings(tmp_path: Path):
    """4 simultaneous cold 32K chats sharing a system prompt execute 1 cold prefill
    first (warming upstream prefix cache), then admit the 3 warm siblings in parallel."""
    warmed = False
    cold_prefills = 0
    warm_hits = 0
    lock = threading.Lock()

    class PrefixCacheEngine(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            payload = b'{"data": [{"id": "qwen4-35b-a3b"}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            nonlocal warmed, cold_prefills, warm_hits
            n = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(n)
            with lock:
                is_warm = warmed
                if is_warm:
                    warm_hits += 1
                else:
                    cold_prefills += 1
            time.sleep(0.01 if is_warm else 0.12)
            with lock:
                warmed = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            _write_chunked(self, _sse_chunk({"content": "warm" if is_warm else "cold"}))
            _write_chunked(self, _sse_chunk({}, "stop") + b"data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    with ExitStack() as stack:
        upstream = _start_server(stack, PrefixCacheEngine)
        route = _make_route(
            tmp_path,
            upstream,
            engine_extra={
                "family": "omarchy-mlx",
                "max_inflight": 4,
                "max_inflight_tokens": 200_000,
                "prefix_warmup": True,
            },
        )
        router = load_router(route)
        server = make_server(router, "127.0.0.1", 0)
        server.daemon_threads = True
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        stack.callback(t.join, 2.0)
        stack.callback(server.server_close)
        stack.callback(server.shutdown)
        door = f"http://127.0.0.1:{server.server_address[1]}"

        shared_sys = "system-doc-" + ("A" * 40_000)
        results: list[tuple[int, bytes]] = []
        rlock = threading.Lock()

        def run_one(i: int):
            res = _post_chat(door, {
                "model": MODEL,
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": f"question {i}"},
                ],
                "stream": True,
            })
            with rlock:
                results.append(res)

        threads = [threading.Thread(target=run_one, args=(i,)) for i in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=10)

        assert len(results) == 4
        assert all(status == 200 for status, _ in results)
        assert cold_prefills == 1
        assert warm_hits == 3
        assert router.metrics()["chat_admission"]["apple"]["prefix_waits_total"] >= 3


def test_egpu_pool_uses_local_bus_and_zero_threshold(tmp_path, monkeypatch):
    route = _make_route(tmp_path, "http://127.0.0.1:9", engine_extra={
        "max_inflight": 2,
        "accelerator": {"external": True, "bus": "00000000:0A:00.0"},
    })
    local = Mock(return_value={"0000:0a:00.0": DeviceHealth(1, 4096)})
    monkeypatch.setattr(router_pool.egpu_health, "probe_local_egpus", local)
    router = load_router(route)
    with router._chat_gates["apple"].admit(1):
        local.assert_not_called()  # no implicit probing for legacy configurations
    assert router.probe_egpu_pool() == {"apple": DeviceHealth(1, 4096)}
    local.assert_called_once_with({"0000:0a:00.0"})
    route.write_text(json.dumps({**json.loads(route.read_text()), "egpu_thermal_threshold": 0}))
    gate = load_router(route)._chat_gates["apple"]
    with pytest.raises(router_pool.EgpuThermalError, match="exceeds threshold 0"):
        gate.acquire(1, timeout_s=0)
    assert gate.stats()["active_egpu_workers"] == 0


def test_egpu_pool_health_blocks_chat_before_forwarding_and_recovers(tmp_path, monkeypatch):
    calls = []
    docs = {
        "/a/health": {"thermal_throttle_level": 1, "available_vram_bytes": 0},
        "/b/health": {"thermal_throttle_level": 2, "available_vram_bytes": 2**32},
    }

    class Worker(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            calls.append(self.path)
            raw = json.dumps(docs[self.path]).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    with ExitStack() as stack:
        base = _start_server(stack, Worker)
        route = _make_route(tmp_path, base, engine_extra={"max_inflight": 2})
        config = json.loads(route.read_text())
        config["egpu_thermal_threshold"] = 1
        for name, path in (("gpu1", "a"), ("alias", "a"), ("gpu2", "b")):
            config["engines"][name] = {
                "url": f"{base}/{path}", "model": name, "accelerator": {"external": True},
            }
        route.write_text(json.dumps(config))
        router = load_router(route)
        monkeypatch.setattr(router_module, "_healthy", lambda *_: True)
        for model in (MODEL, "gpu1"):
            with pytest.raises(router_module.RouteError, match=r"gpu2.*exceeds threshold 1") as exc:
                router.complete_chat({"model": model})
            assert exc.value.status == 503
        assert calls == ["/a/health", "/b/health"]
        assert router.metrics()["egpu_pool"] == {"gpu1": docs["/a/health"], "gpu2": docs["/b/health"]}
        assert router.metrics()["chat_admission"]["apple"]["admitted_total"] == 0
        docs["/b/health"] = {"thermal_throttle_level": 1, "available_vram_bytes": -1}
        assert router.probe_egpu_pool() == {"gpu1": DeviceHealth(1, 0), "gpu2": DeviceHealth(1, None)}
        assert router.metrics()["egpu_pool"]["gpu2"]["available_vram_bytes"] is None
        with router._chat_engine({"model": "gpu1"}):
            assert router._egpu_workers.active == 1


def test_slot_admission_json_tracks_busy_egpu_workers_and_thermal_limit(tmp_path, thermal_probe, capsys, monkeypatch):
    route = _make_route(tmp_path, "http://127.0.0.1:9", engine_extra={"max_inflight": 2})
    config = json.loads(route.read_text())
    for name, port, slots in (("gpu1", 10, 2), ("gpu2", 11, 1)):
        config["engines"][name] = {
            "url": f"http://127.0.0.1:{port}", "model": name, "max_inflight": slots,
            "accelerator": {"external": True},
        }
    route.write_text(json.dumps(config))
    router = load_router(route)
    monkeypatch.setattr(router_module, "_healthy", lambda *_: True)
    gate = router._chat_gates["apple"]
    gpu = router._chat_gates["gpu1"]

    with gate.admit(1):
        pass
    # Two chats on one external worker count once. A second worker is distinct.
    with gpu.admit(1), gpu.admit(1), router._chat_engine({"model": "gpu2"}):
        thermal_probe.return_value = host_profile.ThermalState.throttled
        gate.tick()
        with gate.admit(1):
            with pytest.raises(TimeoutError):
                gate.acquire(1, timeout_s=0)
            metrics = router.metrics()["chat_admission"]["apple"]
            assert metrics["active_egpu_workers"] == 2
            assert metrics["thermal_throttle_level"] == 1

    with gate.admit(1):
        pass
    thermal_probe.return_value = host_profile.ThermalState.nominal
    gate.tick()
    with gate.admit(1):
        pass

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert all(event["event"] == "agent_slot_admission" for event in events)
    assert all(type(event["thermal_throttle_level"]) is int and type(event["active_egpu_workers"]) is int
               for event in events)
    assert [(e["engine"], e["active_egpu_workers"], e["thermal_throttle_level"]) for e in events] == [
        ("apple", 0, 0), ("gpu1", 1, 0), ("gpu1", 1, 0), ("gpu2", 2, 0),
        ("apple", 2, 1), ("apple", 0, 1), ("apple", 0, 0),
    ]


@pytest.mark.parametrize(("slots", "hot_slots"), [(2, 1), (4, 2), (5, 2)])
def test_thermal_throttling_limits_concurrent_chats_and_logs_once(slots, hot_slots, thermal_probe, caplog):
    thermal_probe.return_value = host_profile.ThermalState.throttled
    gate = ChatAdmissionGate(max_inflight=slots)
    with ExitStack() as active:
        for _ in range(hot_slots):
            active.enter_context(gate.admit(1, timeout_s=0))
        with pytest.raises(TimeoutError, match="chat admission queue timed out"):
            gate.acquire(1, timeout_s=0)
        assert gate.stats()["active_inflight"] == hot_slots
        assert gate.stats()["effective_max_inflight"] == hot_slots
    assert caplog.messages == [f"Thermal throttling: reducing chat slots from {slots} to {hot_slots}"]
    thermal_probe.assert_called_once()


def test_thermal_throttling_never_blocks_the_only_slot(thermal_probe, caplog):
    thermal_probe.return_value = host_profile.ThermalState.throttled
    gate = ChatAdmissionGate(max_inflight=1)
    with gate.admit(1, timeout_s=0):
        assert gate.stats()["active_inflight"] == 1
    assert not caplog.messages


@pytest.mark.parametrize(("cpu_millic", "gpu_c"), [(90000, 84), (89999, 85)], ids=["cpu", "gpu"])
def test_thermal_tick_caps_slots_before_os_throttling(tmp_path, thermal_probe, monkeypatch, cpu_millic, gpu_c):
    thermal_probe.side_effect = lambda **kwargs: thermal_state("linux", root=tmp_path, **kwargs)
    cpu = tmp_path / "sys/class/hwmon/hwmon0"
    cpu.mkdir(parents=True)
    (cpu / "name").write_text("k10temp\n")
    (cpu / "temp1_input").write_text("unavailable\n")
    die = cpu / "temp2_input"
    die.write_text("89999\n")
    run = Mock(return_value="Not Active, Not Active, 84")
    monkeypatch.setattr(router_pool, "run_command", run)
    gate = ChatAdmissionGate(max_inflight=4)
    with gate.admit(1), gate.admit(1):
        assert gate.stats()["effective_max_inflight"] == 4
        run.assert_called_once()
        assert "temperature.gpu" in run.call_args.args[0][1]

        die.write_text(f"{cpu_millic}\n")
        run.return_value = f"Not Active, Not Active, [N/A]\n[N/A], [N/A], {gpu_c}"
        gate.tick()
        assert gate.stats()["effective_max_inflight"] == 2
        with pytest.raises(TimeoutError):
            gate.acquire(1, timeout_s=0)

        die.write_text("89999\n")
        run.return_value = "Not Active, Not Active, 84"
        gate.tick()
        assert gate.stats()["effective_max_inflight"] == 4
        with gate.admit(1, timeout_s=0):
            assert gate.stats()["active_inflight"] == 3


@pytest.fixture
def macos_clock(thermal_probe, monkeypatch):
    thermal_probe.side_effect = lambda **kwargs: thermal_state("darwin", **kwargs)
    clock = Mock()
    clock.monotonic.return_value = 1
    monkeypatch.setattr(router_pool, "time", clock)
    return clock


def test_thermal_limit_refreshes_before_dispatching_queued_chats(macos_clock, monkeypatch, caplog):
    # The macOS governor can change pressure without ever reporting a CPU speed cap.
    pressure = "0"

    def run(argv, *, timeout):
        if argv == ("pmset", "-g", "therm"):
            assert timeout == 0.25
            macos_clock.monotonic.return_value += 0.125
            return "Note: No CPU power status has been recorded"
        assert argv == host_profile.MACOS_THERMAL
        assert timeout == 0.125
        return pressure

    monkeypatch.setattr(router_pool, "run_command", run)
    gate = ChatAdmissionGate(max_inflight=2)
    with ThreadPoolExecutor(1) as pool, gate.admit(1), gate.admit(1) as second:
        waiting = pool.submit(gate.acquire, 1, timeout_s=5)
        deadline = time.monotonic() + 2
        while not gate.stats()["queued"] and time.monotonic() < deadline:
            time.sleep(0.001)
        assert gate.stats()["queued"] == 1

        pressure = "2"
        macos_clock.monotonic.return_value += 2
        second.release()
        assert gate.stats()["effective_max_inflight"] == 1
        assert gate.stats()["queued"] == 1
        assert gate.stats()["active_inflight"] == 1
        macos_clock.monotonic.return_value += 2
        with pytest.raises(TimeoutError):
            gate.acquire(1, timeout_s=0)
        assert len(caplog.messages) == 1

        pressure = "0"
        macos_clock.monotonic.return_value += 2
        with pytest.raises(TimeoutError):
            gate.acquire(1, timeout_s=0)
        assert gate.stats()["active_inflight"] == 2
        waiting.result(timeout=1).release()


def test_thermal_probe_does_not_launch_another_command_after_deadline(macos_clock, monkeypatch):
    def slow_pmset(argv, *, timeout):
        assert argv == ("pmset", "-g", "therm")
        macos_clock.monotonic.return_value += timeout
        raise TimeoutError

    monkeypatch.setattr(router_pool, "run_command", slow_pmset)
    gate = ChatAdmissionGate(max_inflight=4)
    gate.tick()
    assert gate.stats()["effective_max_inflight"] == 4


def test_thermal_tick_survives_arrival_at_idle_unlock(thermal_probe, monkeypatch):
    monkeypatch.setattr(router_pool, "THERMAL_TICK_S", 0.01)
    gate = ChatAdmissionGate(max_inflight=4)
    lock = gate._lock
    with ExitStack() as chats:
        @contextmanager
        def admit_on_unlock():
            with lock:
                yield
            gate._lock = lock
            assert gate._ticker is None
            chats.enter_context(gate.admit(1))
            thermal_probe.return_value = host_profile.ThermalState.throttled

        # Run the retiring ticker inline so the chat arrives at its first unlock.
        gate._ticker = threading.current_thread()
        gate._lock = admit_on_unlock()
        gate._run_ticker()

        assert gate._ticker is not None
        deadline = time.monotonic() + 2
        while gate.stats()["effective_max_inflight"] != 2 and time.monotonic() < deadline:
            time.sleep(0.002)
        assert gate.stats()["effective_max_inflight"] == 2


def test_thermal_tick_restarts_after_probe_error_while_busy(thermal_probe, monkeypatch):
    monkeypatch.setattr(router_pool, "THERMAL_TICK_S", 0.01)
    gate = ChatAdmissionGate(max_inflight=4)
    gate._ticker = threading.current_thread()

    def fail_once(**kwargs):
        thermal_probe.side_effect = None
        raise RuntimeError("probe failed")

    with gate.admit(1):
        thermal_probe.side_effect = fail_once
        with pytest.raises(RuntimeError, match="probe failed"):
            gate._run_ticker()
        assert gate._ticker is not None and gate._ticker is not threading.current_thread()
        assert gate._ticker.is_alive()


def test_thermal_tick_probes_while_busy_stops_once_idle_and_restarts(thermal_probe, monkeypatch):
    tick = 0.02
    monkeypatch.setattr(router_pool, "THERMAL_TICK_S", tick)
    gate = ChatAdmissionGate(max_inflight=4)
    assert thermal_probe.call_count == 0  # an unused gate has no tick

    def within(seconds: float, reached) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline and not reached():
            time.sleep(0.002)
        return reached()

    with gate.admit(1):
        assert within(2, lambda: thermal_probe.call_count >= 3)  # probed every tick while busy
    time.sleep(0.2)  # long enough for the tick to find the gate idle and exit
    idle = thermal_probe.call_count
    time.sleep(0.2)
    assert thermal_probe.call_count == idle  # an idle gate is not probed

    with gate.admit(1):
        assert within(2, lambda: thermal_probe.call_count >= idle + 3)  # a fresh tick on the next busy moment


def test_thermal_drop_reaches_a_busy_gate_within_one_tick_and_keeps_inflight_chats(
    tmp_path, thermal_probe, monkeypatch, caplog, capsys
):
    """Through the serving door: a thermal drop with no new arrival halves the ceiling within
    one tick, the four chats in flight finish whole, a chat that arrives later waits for the
    lower ceiling instead of being refused, the pool drains to that ceiling and holds there,
    and a recovery lifts it within one tick."""
    tick = 0.1
    monkeypatch.setattr(router_pool, "THERMAL_TICK_S", tick)
    lock = threading.Lock()
    holds = [threading.Event() for _ in range(6)]
    arrivals: list[tuple[int, bool]] = []
    state = {"active": 0, "hot": False}

    class HoldingEngine(BaseHTTPRequestHandler):
        """Streams a chat's first event, then holds the chat open until the test lets it finish."""

        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            payload = b'{"data": [{"id": "qwen4-35b-a3b"}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            chat = json.loads(self.rfile.read(n))["messages"][0]["content"]
            i = int(chat.removeprefix("chat-"))
            with lock:
                state["active"] += 1
                arrivals.append((i, state["hot"]))
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                # Two events before the hold: the relay forwards the first with the block
                # that carries the second.
                _write_chunked(self, _sse_chunk({"content": f"chat-{i} first"}))
                _write_chunked(self, _sse_chunk({"content": f"chat-{i} second"}))
                holds[i].wait(timeout=10)
                _write_chunked(self, _sse_chunk({"content": f"chat-{i} last"}))
                _write_chunked(self, _sse_chunk({}, "stop") + b"data: [DONE]\n\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            finally:
                with lock:
                    state["active"] -= 1

    with ExitStack() as stack:
        upstream = _start_server(stack, HoldingEngine)
        route = _make_route(tmp_path, upstream, engine_extra={
            "max_inflight": 4, "prefix_warmup": False, "accelerator": {"external": True},
        })
        router = load_router(route)
        server = make_server(router, "127.0.0.1", 0)
        server.daemon_threads = True
        served = threading.Thread(target=server.serve_forever, daemon=True)
        served.start()
        stack.callback(served.join, 2.0)
        stack.callback(server.server_close)
        stack.callback(server.shutdown)
        door = f"http://127.0.0.1:{server.server_address[1]}"

        def admission() -> dict[str, int]:
            with urllib.request.urlopen(f"{door}/metrics.json", timeout=5) as resp:
                return json.load(resp)["chat_admission"]["apple"]

        def within_one_tick(reached, what: str) -> None:
            """`reached` holds on the gate's published state before one thermal tick has passed."""
            deadline = time.monotonic() + tick + 0.5  # the tick, the probe's own bound, scheduling slack
            seen: dict[str, int] = {}
            while time.monotonic() < deadline:
                seen = admission()
                if reached(seen):
                    return
                time.sleep(0.005)
            pytest.fail(f"{what} within one tick: {seen}")

        def settled(reached, what: str) -> dict[str, int]:
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                seen = admission()
                if reached(seen):
                    return seen
                time.sleep(0.005)
            pytest.fail(f"{what}: {admission()}")

        results: dict[int, dict[str, Any]] = {}
        first_event = [threading.Event() for _ in range(6)]
        finished = [threading.Event() for _ in range(6)]

        def chat(i: int) -> None:
            def run() -> None:
                out: dict[str, Any] = {}
                try:
                    req = urllib.request.Request(
                        f"{door}/v1/chat/completions",
                        data=json.dumps({
                            "model": MODEL,
                            "messages": [{"role": "user", "content": f"chat-{i}"}],
                            "stream": True,
                        }).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        out["status"] = resp.status
                        out["first"] = resp.readline()
                        first_event[i].set()
                        out["rest"] = resp.read()
                except Exception as error:  # a dropped chat is the finding, not an error to raise
                    out["error"] = repr(error)
                finally:
                    results[i] = out
                    finished[i].set()

            threading.Thread(target=run, daemon=True).start()

        def wait_for(events: list[threading.Event], what: str) -> None:
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and not all(event.is_set() for event in events):
                time.sleep(0.005)
            assert all(event.is_set() for event in events), what

        # Four chats are mid-stream: the gate is busy and nothing else arrives.
        for i in range(4):
            chat(i)
        wait_for([first_event[i] for i in range(4)], "four chats did not stream a first event")
        assert settled(lambda s: s["active_inflight"] == 4, "four chats in flight")["effective_max_inflight"] == 4
        assert state["active"] == 4

        # The machine starts throttling. No chat arrives to notice it: four are only in flight.
        thermal_probe.return_value = host_profile.ThermalState.throttled
        state["hot"] = True
        within_one_tick(lambda s: s["effective_max_inflight"] == 2, "the ceiling did not drop")
        assert state["active"] == 4  # no lease was revoked
        assert not any(finished[i].is_set() for i in range(4))

        # A chat that arrives now waits for the lower ceiling: neither refused nor admitted.
        chat(4)
        within_one_tick(lambda s: s["queued"] == 1, "the fifth chat was not held")
        time.sleep(3 * tick)
        held = admission()
        assert (held["active_inflight"], held["queued"], held["effective_max_inflight"]) == (4, 1, 2)
        assert not finished[4].is_set()

        # Two chats finish: the pool drains to the new ceiling and holds there.
        holds[0].set()
        holds[1].set()
        wait_for([finished[0], finished[1]], "the finished chats did not complete")
        time.sleep(3 * tick)
        assert (admission()["active_inflight"], admission()["queued"]) == (2, 1)
        assert not finished[4].is_set()

        # A third finishes: the waiting chat takes the one freed slot, and no more than that.
        holds[2].set()
        wait_for([first_event[4]], "the waiting chat was not admitted")
        assert (admission()["active_inflight"], admission()["queued"]) == (2, 0)
        chat(5)
        within_one_tick(lambda s: s["queued"] == 1, "the sixth chat was not held")
        time.sleep(3 * tick)
        assert (admission()["active_inflight"], admission()["queued"]) == (2, 1)
        assert not finished[5].is_set()
        # Only the fifth chat reached the engine while throttled, after the pool had drained.
        assert [i for i, hot in arrivals if hot] == [4]

        # The machine cools: the ceiling is back within one tick and the waiting chat goes through.
        thermal_probe.return_value = host_profile.ThermalState.nominal
        state["hot"] = False
        within_one_tick(lambda s: s["effective_max_inflight"] == 4 and s["queued"] == 0, "the ceiling did not recover")
        wait_for([first_event[5]], "the sixth chat was not admitted after the recovery")
        assert admission()["active_inflight"] == 3

        # Every chat that was in flight at the drop finished with its whole answer.
        for i in (3, 4, 5):
            holds[i].set()
        wait_for([finished[i] for i in range(6)], "every chat did not finish")
        assert admission()["active_inflight"] == 0
        for i in range(6):
            expected = (
                _sse_chunk({"content": f"chat-{i} first"})
                + _sse_chunk({"content": f"chat-{i} second"})
                + _sse_chunk({"content": f"chat-{i} last"})
                + _sse_chunk({}, "stop")
                + b"data: [DONE]\n\n"
            )
            assert results[i].get("status") == 200, results[i]
            assert results[i]["first"] + results[i]["rest"] == expected
        assert caplog.messages.count("Thermal throttling: reducing chat slots from 4 to 2") == 1
        # Both queued while hot, but only the fifth was granted while hot.
        events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
        assert [(e["active_egpu_workers"], e["thermal_throttle_level"]) for e in events] == [
            (1, 0), (1, 0), (1, 0), (1, 0), (1, 1), (1, 0),
        ]
        assert admission()["active_egpu_workers"] == 0

        # An idle gate is not probed: the tick stops within one tick of the last chat.
        probes = thermal_probe.call_count
        time.sleep(3 * tick)
        assert thermal_probe.call_count - probes <= 1


def test_priority_p0_jumps_ahead_of_queued_background_work():
    gate = ChatAdmissionGate(max_inflight=1, max_inflight_tokens=40_000, prefix_warmup=False)
    order: list[str] = []
    started_holder = threading.Event()
    release_holder = threading.Event()

    def holder():
        with gate.admit(32_000, priority=2):
            started_holder.set()
            release_holder.wait(timeout=5.0)

    def waiter(label: str, tokens: int, priority: int, delay: float):
        time.sleep(delay)
        with gate.admit(tokens, priority=priority):
            order.append(label)

    t0 = threading.Thread(target=holder)
    t_bg1 = threading.Thread(target=waiter, args=("bg-p3", 32_000, 3, 0.02))
    t_bg2 = threading.Thread(target=waiter, args=("bg-p2", 32_000, 2, 0.04))
    t_p0 = threading.Thread(target=waiter, args=("interactive-p0", 512, 0, 0.08))

    t0.start()
    assert started_holder.wait(timeout=2.0)
    t_bg1.start()
    t_bg2.start()
    t_p0.start()
    time.sleep(0.15)
    release_holder.set()
    for t in (t0, t_bg1, t_bg2, t_p0):
        t.join(timeout=5.0)

    assert order[0] == "interactive-p0"
    assert set(order) == {"interactive-p0", "bg-p2", "bg-p3"}


def test_engine_rwlock_excludes_writers_while_readers_share():
    rw = EngineRWLock()
    events: list[str] = []
    both_reading = threading.Barrier(2, timeout=3.0)
    writer_queued = threading.Event()
    release_readers = threading.Event()

    def reader(idx: int):
        with rw.shared():
            events.append(f"r{idx}-enter")
            both_reading.wait()
            release_readers.wait(timeout=3.0)
            events.append(f"r{idx}-exit")

    def writer():
        writer_queued.set()
        with rw.exclusive():
            events.append("w-enter")
            time.sleep(0.03)
            events.append("w-exit")

    r1 = threading.Thread(target=reader, args=(1,))
    r2 = threading.Thread(target=reader, args=(2,))
    r1.start()
    r2.start()
    time.sleep(0.05)
    w = threading.Thread(target=writer)
    w.start()
    assert writer_queued.wait(timeout=2.0)
    time.sleep(0.05)
    assert "w-enter" not in events
    release_readers.set()
    for t in (r1, r2, w):
        t.join(timeout=5.0)

    assert events.index("w-enter") > events.index("r1-exit")
    assert events.index("w-enter") > events.index("r2-exit")


@pytest.mark.parametrize("slots", ["sandrunes_slots", "llamacpp_slots"])
def test_slot_admission_cannot_share_batch_chat(tmp_path: Path, slots: str):
    route = _make_route(tmp_path, "http://127.0.0.1:9", engine_extra={
        "max_inflight": 2, slots: {"max_inflight": 2},
    })
    with pytest.raises(ValueError, match=f"{slots} cannot share admission with batch chat"):
        load_router(route)


def test_legacy_default_endpoint_keeps_exclusive_lock_defaults(tmp_path: Path):
    route = _make_route(tmp_path, "http://127.0.0.1:9")
    router = load_router(route)
    ep = router.endpoints["apple"]
    assert ep.max_inflight == 1
    assert ep.max_inflight_tokens == 0
    assert ep.health_cache_s == 0.0
    assert "apple" not in router._chat_gates
    assert "chat_admission" not in router.metrics()


def test_parse_governor_ceiling_and_models_admission_contract():
    gov = router_pool.ThermalGovernorCeiling
    parse = router_pool.parse_governor_ceiling
    parse_models = router_pool.parse_models_governor_ceiling

    assert parse({"state": "nominal", "max_agent_slots": 8}) == gov("nominal", 8)
    assert parse({"state": "throttled", "max_agent_slots": 4, "batch_size_multiplier": 0.5}) == gov("throttled", 4)
    assert parse({"state": "critical", "max_agent_slots": 1}) == gov("critical", 1)
    assert parse({"state": "throttled", "max_agent_slots": None}) == gov("throttled", None)
    assert parse({"state": "unknown-band", "max_agent_slots": 3}) == gov(None, 3)
    # Reject booleans, zero, negatives, non-ints, and non-governed payloads.
    assert parse({"state": "nominal", "max_agent_slots": True}) == gov("nominal", None)
    assert parse({"state": "nominal", "max_agent_slots": 0}) == gov("nominal", None)
    assert parse({"state": "nominal", "max_agent_slots": -2}) == gov("nominal", None)
    assert parse({"status": "ok"}) is None
    assert parse({"state": "bad", "max_agent_slots": "4"}) is None

    models_doc = {
        "object": "list",
        "data": [{"id": "/models/qwen4-35b-a3b", "admission": {"state": "throttled", "max_agent_slots": 2}}],
    }
    assert parse_models(models_doc, MODEL) == gov("throttled", 2)
    assert parse_models({"object": "list", "data": [{"id": MODEL}]}, MODEL) is None


def test_effective_slot_ceiling_combines_governor_and_host_state():
    gov = router_pool.ThermalGovernorCeiling
    calc = router_pool.effective_slot_ceiling
    nominal = host_profile.ThermalState.nominal
    throttled = host_profile.ThermalState.throttled

    assert calc(4, host_state=nominal, governor=None) == (4, 0)
    assert calc(4, host_state=throttled, governor=None) == (2, 1)
    assert calc(4, host_state=nominal, governor=gov("nominal", 4)) == (4, 0)
    assert calc(4, host_state=nominal, governor=gov("throttled", 2)) == (2, 1)
    assert calc(4, host_state=nominal, governor=gov("critical", 1)) == (1, 2)
    # Critical always floors to 1 even if a payload sends a higher number.
    assert calc(8, host_state=nominal, governor=gov("critical", 4)) == (1, 2)
    # Dynamic non-half ceilings clamp to [1, max_inflight].
    assert calc(8, host_state=nominal, governor=gov("throttled", 6)) == (6, 1)
    assert calc(8, host_state=nominal, governor=gov("throttled", 3)) == (3, 1)
    assert calc(8, host_state=nominal, governor=gov("nominal", 16)) == (8, 0)
    # Pre-admission null max_agent_slots falls back to governor state.
    assert calc(8, host_state=nominal, governor=gov("nominal", None)) == (8, 0)
    assert calc(8, host_state=nominal, governor=gov("throttled", None)) == (4, 1)
    assert calc(8, host_state=nominal, governor=gov("critical", None)) == (1, 2)
    # Stricter of host OS and upstream governor always wins.
    assert calc(8, host_state=throttled, governor=gov("nominal", 8)) == (4, 1)
    assert calc(8, host_state=throttled, governor=gov("throttled", 6)) == (4, 1)
    assert calc(8, host_state=throttled, governor=gov("critical", 1)) == (1, 2)


def test_gate_dynamic_governor_ceilings_reduce_and_increase_active_slots(monkeypatch):
    """Gate polls governor /health, steps down 4 -> 2 -> 1 without dropping live leases,
    keeps the cap across transient /health errors, and dispatches queued waiters on every
    step up (1 -> 2 -> 4)."""
    gov_doc: dict[str, Any] = {"state": "nominal", "max_agent_slots": 4}
    fail_health = False

    class GovernorServer(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            if fail_health:
                self.send_response(503)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            raw = json.dumps(gov_doc).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    with ExitStack() as stack:
        url = _start_server(stack, GovernorServer)
        gate = ChatAdmissionGate(max_inflight=4, governor_url=url)
        with ThreadPoolExecutor(3) as pool:
            l1 = gate.acquire(1, timeout_s=0)
            l2 = gate.acquire(1, timeout_s=0)
            assert (gate.stats()["effective_max_inflight"], gate.stats()["thermal_throttle_level"]) == (4, 0)

            # Drop 4 -> 2 (throttled): 2 live leases stay active, 3rd cannot enter.
            gov_doc.update(state="throttled", max_agent_slots=2)
            gate.tick()
            assert (gate.stats()["effective_max_inflight"], gate.stats()["thermal_throttle_level"]) == (2, 1)
            with pytest.raises(TimeoutError):
                gate.acquire(1, timeout_s=0)

            # Drop 2 -> 1 (critical): release 1 lease -> 1 active, 2nd still blocked.
            gov_doc.update(state="critical", max_agent_slots=1)
            gate.tick()
            assert (gate.stats()["effective_max_inflight"], gate.stats()["thermal_throttle_level"]) == (1, 2)
            l2.release()
            with pytest.raises(TimeoutError):
                gate.acquire(1, timeout_s=0)

            # Transient /health error must keep the critical ceiling (fail-safe).
            fail_health = True
            gate.tick()
            assert (gate.stats()["effective_max_inflight"], gate.stats()["thermal_throttle_level"]) == (1, 2)
            fail_health = False

            # Queue 3 waiters while at critical (1 active, 3 queued).
            waiters = [pool.submit(gate.acquire, 1, timeout_s=5) for _ in range(3)]
            deadline = time.monotonic() + 2
            while gate.stats()["queued"] < 3 and time.monotonic() < deadline:
                time.sleep(0.002)
            assert gate.stats()["queued"] == 3

            # Partial recovery 1 -> 2 (throttled): immediately dispatches 1 waiter without waiting for nominal.
            gov_doc.update(state="throttled", max_agent_slots=2)
            gate.tick()
            deadline = time.monotonic() + 2
            while gate.stats()["active_inflight"] != 2 and time.monotonic() < deadline:
                time.sleep(0.002)
            assert (gate.stats()["effective_max_inflight"], gate.stats()["thermal_throttle_level"]) == (2, 1)
            assert (gate.stats()["active_inflight"], gate.stats()["queued"]) == (2, 2)

            # Full recovery 2 -> 4 (nominal): immediately dispatches the remaining 2 waiters.
            gov_doc.update(state="nominal", max_agent_slots=4)
            gate.tick()
            leases = [w.result(timeout=2) for w in waiters]
            assert (gate.stats()["effective_max_inflight"], gate.stats()["thermal_throttle_level"]) == (4, 0)
            assert (gate.stats()["active_inflight"], gate.stats()["queued"]) == (4, 0)

            l1.release()
            for lease in leases:
                lease.release()
            assert gate.stats()["active_inflight"] == 0


def test_door_wires_dynamic_thermal_governor_ceilings_end_to_end(tmp_path: Path, monkeypatch, capsys):
    """End-to-end through make_server: /v1/models advertises the omarchy-mlx admission block,
    enabling /health governor ticks. Transitions nominal(4) -> throttled(2) -> critical(1) ->
    throttled(2) -> nominal(4) reduce and increase active slots without dropping live chats."""
    tick = 0.08
    monkeypatch.setattr(router_pool, "THERMAL_TICK_S", tick)
    lock = threading.Lock()
    governor = {"state": "nominal", "max_agent_slots": 4}
    holds = [threading.Event() for _ in range(7)]
    health_polls = 0

    class GovernedEngine(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            nonlocal health_polls
            with lock:
                snap = dict(governor)
                if self.path == "/health":
                    health_polls += 1
            if self.path == "/v1/models":
                payload = json.dumps({
                    "object": "list",
                    "data": [{"id": MODEL, "admission": snap}],
                }).encode()
            elif self.path == "/health":
                payload = json.dumps({**snap, "batch_size_multiplier": snap["max_agent_slots"] / 4.0}).encode()
            else:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            i = int(json.loads(self.rfile.read(n))["messages"][0]["content"].removeprefix("agent-"))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            _write_chunked(self, _sse_chunk({"content": f"agent-{i} open"}))
            _write_chunked(self, _sse_chunk({"content": f"agent-{i} ready"}))
            holds[i].wait(timeout=10)
            _write_chunked(self, _sse_chunk({"content": f"agent-{i} done"}))
            _write_chunked(self, _sse_chunk({}, "stop") + b"data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    with ExitStack() as stack:
        upstream = _start_server(stack, GovernedEngine)
        route = _make_route(tmp_path, upstream, engine_extra={
            "family": "omarchy-mlx", "max_inflight": 4, "prefix_warmup": False,
        })
        router = load_router(route)
        server = make_server(router, "127.0.0.1", 0)
        server.daemon_threads = True
        served = threading.Thread(target=server.serve_forever, daemon=True)
        served.start()
        stack.callback(served.join, 2.0)
        stack.callback(server.server_close)
        stack.callback(server.shutdown)
        door = f"http://127.0.0.1:{server.server_address[1]}"

        def admission() -> dict[str, int]:
            with urllib.request.urlopen(f"{door}/metrics.json", timeout=5) as resp:
                return json.load(resp)["chat_admission"]["apple"]

        def wait_state(pred, what: str, timeout: float = 2.0) -> dict[str, int]:
            deadline = time.monotonic() + timeout
            seen: dict[str, int] = {}
            while time.monotonic() < deadline:
                seen = admission()
                if pred(seen):
                    return seen
                time.sleep(0.005)
            pytest.fail(f"{what}: {seen}")

        results: dict[int, tuple[int, bytes]] = {}
        opened = [threading.Event() for _ in range(7)]
        done = [threading.Event() for _ in range(7)]

        def launch(i: int) -> None:
            def run() -> None:
                req = urllib.request.Request(
                    f"{door}/v1/chat/completions",
                    data=json.dumps({
                        "model": MODEL,
                        "messages": [{"role": "user", "content": f"agent-{i}"}],
                        "stream": True,
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=20) as resp:
                    first = resp.readline()
                    opened[i].set()
                    rest = resp.read()
                    results[i] = (resp.status, first + rest)
                done[i].set()

            threading.Thread(target=run, daemon=True).start()

        # 1. Nominal (4 slots): 4 concurrent agents run in parallel.
        for i in range(4):
            launch(i)
        assert all(opened[i].wait(5) for i in range(4))
        s = wait_state(lambda m: m["active_inflight"] == 4, "4 active slots")
        assert (s["effective_max_inflight"], s["thermal_throttle_level"]) == (4, 0)

        # 2. Governor drops to throttled (2), then critical (1) with no arrivals.
        with lock:
            governor.update(state="throttled", max_agent_slots=2)
        s = wait_state(lambda m: m["effective_max_inflight"] == 2 and m["thermal_throttle_level"] == 1,
                       "ceiling did not drop to throttled (2)")
        assert s["active_inflight"] == 4  # live leases untouched

        with lock:
            governor.update(state="critical", max_agent_slots=1)
        wait_state(lambda m: m["effective_max_inflight"] == 1 and m["thermal_throttle_level"] == 2,
                   "ceiling did not drop to critical (1)")

        # Drain 3 of the 4 agents -> 1 active; enqueue agents 4, 5, 6 while critical.
        for i in (0, 1, 2):
            holds[i].set()
        assert all(done[i].wait(5) for i in (0, 1, 2))
        for i in (4, 5, 6):
            launch(i)
        s = wait_state(lambda m: m["active_inflight"] == 1 and m["queued"] == 3,
                       "critical ceiling did not hold 3 queued agents")
        assert not any(opened[i].is_set() for i in (4, 5, 6))

        # 3. Governor steps up critical (1) -> throttled (2): 1 queued agent admitted.
        with lock:
            governor.update(state="throttled", max_agent_slots=2)
        wait_state(lambda m: m["effective_max_inflight"] == 2 and m["active_inflight"] == 2 and m["queued"] == 2,
                   "step-up to throttled (2) did not admit one queued agent")
        deadline = time.monotonic() + 5
        while not any(opened[i].is_set() for i in (4, 5, 6)) and time.monotonic() < deadline:
            time.sleep(0.005)
        assert sum(opened[i].is_set() for i in (4, 5, 6)) == 1

        # 4. Governor steps up throttled (2) -> nominal (4): remaining 2 queued agents admitted.
        with lock:
            governor.update(state="nominal", max_agent_slots=4)
        wait_state(lambda m: m["effective_max_inflight"] == 4 and m["active_inflight"] == 4 and m["queued"] == 0,
                   "recovery to nominal (4) did not admit remaining queued agents")
        assert all(opened[i].wait(5) for i in (4, 5, 6))

        # Complete all remaining agents and verify every stream finished cleanly.
        for i in (3, 4, 5, 6):
            holds[i].set()
        assert all(done[i].wait(5) for i in range(7))
        assert all(results[i][0] == 200 and b"[DONE]" in results[i][1] for i in range(7))
        assert health_polls >= 1

        events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
        levels = [e["thermal_throttle_level"] for e in events]
        assert levels == [0, 0, 0, 0, 1, 0, 0]
