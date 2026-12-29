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


def _wait_for_admission(stats, *, queued, prefix_waits=0):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        state = stats()
        if state["queued"] == queued and state["prefix_waits_total"] == prefix_waits:
            return
        time.sleep(0.001)
    pytest.fail(f"expected {queued} queued and {prefix_waits} prefix waits: {stats()}")


def test_single_flight_prefix_warmup_coalesces_cold_32k_siblings(tmp_path: Path):
    """4 simultaneous cold 32K chats sharing a system prompt execute 1 cold prefill
    first (warming upstream prefix cache), then admit the 3 warm siblings in parallel."""
    finish_prefill = threading.Event()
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
            if not is_warm:
                finish_prefill.wait(timeout=10)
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
        try:
            _wait_for_admission(lambda: router.metrics()["chat_admission"]["apple"], queued=0, prefix_waits=3)
        finally:
            finish_prefill.set()
            for th in threads:
                th.join(timeout=10)

        assert len(results) == 4
        assert all(status == 200 for status, _ in results)
        assert cold_prefills == 1
        assert warm_hits == 3
        assert router.metrics()["chat_admission"]["apple"]["prefix_waits_total"] >= 3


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
        _wait_for_admission(gate.stats, queued=1)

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
    tmp_path, thermal_probe, monkeypatch, caplog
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
        route = _make_route(tmp_path, upstream, engine_extra={"max_inflight": 4, "prefix_warmup": False})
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

        # An idle gate is not probed: the tick stops within one tick of the last chat.
        probes = thermal_probe.call_count
        time.sleep(3 * tick)
        assert thermal_probe.call_count - probes <= 1


def test_warmed_follower_backfills_behind_a_token_blocked_chat():
    gate = ChatAdmissionGate(max_inflight=4, max_inflight_tokens=81_920)
    with (
        ThreadPoolExecutor(2) as pool,
        gate.admit(32_768, prefix_key="shared") as leader,
        gate.admit(32_768) as other,
    ):
        large = pool.submit(gate.acquire, 32_768, priority=3, timeout_s=10)
        short = pool.submit(gate.acquire, 4096, priority=0, prefix_key="shared", timeout_s=0)
        _wait_for_admission(gate.stats, queued=1, prefix_waits=1)

        # First byte frees no tokens. Only the follower fits in the remaining 16K.
        assert not short.done()
        leader.mark_warm()
        follower = short.result(timeout=2)
        assert gate.stats()["active_tokens"] == 69_632
        assert gate.stats()["queued"] == 1
        follower.release()
        assert not large.done()
        other.release()
        large.result(timeout=2).release()

    stats = gate.stats()
    assert stats["admitted_total"] == 4
    assert stats["active_inflight"] == stats["active_tokens"] == stats["queued"] == 0


def test_backfill_does_not_bypass_an_eligible_priority_waiter(monkeypatch):
    gate = ChatAdmissionGate(max_inflight=2)
    with ThreadPoolExecutor(1) as pool, gate.admit(1), gate.admit(1) as second:
        interactive = pool.submit(gate.acquire, 4096, priority=0, timeout_s=10)
        _wait_for_admission(gate.stats, queued=1)

        # A fourth chat arrives after release frees a slot but before it dispatches.
        refresh = gate._refresh_thermal_limit

        def arrive_during_refresh():
            monkeypatch.setattr(gate, "_refresh_thermal_limit", refresh)
            with pytest.raises(TimeoutError):
                gate.acquire(1, priority=3, timeout_s=0)

        monkeypatch.setattr(gate, "_refresh_thermal_limit", arrive_during_refresh)
        second.release()
        interactive.result(timeout=2).release()

    assert gate.stats()["admitted_total"] == 3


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
