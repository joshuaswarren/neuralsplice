"""Tests for PR #2: composer MLX-LM passthrough fast path, keep-alive pooling,
TCP_NODELAY, priority forwarding, zero-reencode SSE relay, and 32K/4 admission."""
from __future__ import annotations

import concurrent.futures
import http.server
import json
import socket
import threading
import time
from io import BytesIO
from pathlib import Path

import pytest

from hccomposer import chat_stream
from hccomposer.http_limits import LimitedHandler
from hccomposer.router import RouteError, load_router
from hccomposer.splice_server import Splice, _UpstreamPool
from test_router import serving


def _make_mlx_route(tmp_path: Path, url: str, *, family: str = "omarchy-mlx") -> Path:
    plan = {
        "model": {"n_layers": 32, "n_heads": 32, "n_kv_heads": 8, "head_dim": 128, "kv_bytes_per_elem": 2},
        "engines": {"mlx": {"prefill_s": [0, 0.002, 0], "decode_s": [0.13, 0]}},
        "links": {},
        "modes": [{"type": "single", "engine": "mlx"}],
    }
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "ledger").mkdir(exist_ok=True)
    route = {
        "plan": "plan.json",
        "ledger": "ledger",
        "engines": {
            "mlx": {
                "url": url,
                "model": "Qwen4-35B-A3B-4bit",
                "aliases": ["darkhorse/assistant"],
                "family": family,
            }
        },
    }
    path = tmp_path / "route.json"
    path.write_text(json.dumps(route))
    return path


def test_limited_handler_enables_tcp_nodelay():
    assert LimitedHandler.disable_nagle_algorithm is True


def test_direct_pinned_passthrough_skips_apply_template_and_tokenize_and_reuses_keepalive(tmp_path):
    """Stock MLX-LM has neither /apply-template nor /tokenize; model-pinned
    chat passthrough must hit /v1/chat/completions directly with zero 404
    pre-calls, forward X-Darkhorse-Priority, and reuse HTTP/1.1 sockets."""
    counts = {"models": 0, "apply_template": 0, "tokenize": 0, "chat": 0}
    seen_ports: set[int] = set()
    seen_priorities: list[str | None] = []
    lock = threading.Lock()

    class MlxEngine(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def do_GET(self):
            if self.path == "/v1/models":
                with lock:
                    counts["models"] += 1
                data = json.dumps({"object": "list", "data": [{"id": "Qwen4-35B-A3B-4bit"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            if self.path == "/apply-template":
                with lock:
                    counts["apply_template"] += 1
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self.path == "/tokenize":
                with lock:
                    counts["tokenize"] += 1
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self.path == "/v1/chat/completions":
                with lock:
                    counts["chat"] += 1
                    seen_ports.add(self.client_address[1])
                    seen_priorities.append(self.headers.get("X-Darkhorse-Priority"))
                if body.get("stream"):
                    sse = (
                        b'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
                        b'"model":"Qwen4-35B-A3B-4bit","choices":[{"index":0,'
                        b'"delta":{"content":"hi"},"finish_reason":null}]}\n\n'
                        b'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
                        b'"model":"Qwen4-35B-A3B-4bit","choices":[{"index":0,'
                        b'"delta":{},"finish_reason":"stop"}]}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(sse)))
                    self.end_headers()
                    self.wfile.write(sse)
                    return
                ans = json.dumps({
                    "id": "c1", "object": "chat.completion", "created": 1,
                    "model": "Qwen4-35B-A3B-4bit",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(ans)))
                self.end_headers()
                self.wfile.write(ans)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MlxEngine)
    with serving(srv) as url:
        route = _make_mlx_route(tmp_path, url)
        splice = Splice(load_router(route))
        for _ in range(5):
            sent: list[str] = []
            splice.stream(
                {"model": "Qwen4-35B-A3B-4bit", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8},
                sent.append,
                headers={"X-Darkhorse-Priority": "p0/interactive"},
            )
            assert sent[-1] == "data: [DONE]\n\n"
            assert any('"content":"hi"' in s for s in sent)
        reply = splice.complete(
            {"model": "darkhorse/assistant", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8},
            headers={"x-darkhorse-priority": "p1"},
        )
        assert reply["choices"][0]["message"]["content"] == "ok"

    assert counts["apply_template"] == 0
    assert counts["tokenize"] == 0
    assert counts["models"] == 1  # cached across all 6 calls
    assert counts["chat"] == 6
    assert len(seen_ports) == 1  # single reused HTTP/1.1 keep-alive connection
    assert seen_priorities == ["p0/interactive"] * 5 + ["p1"]


def test_splice_mlx_32k_4_admission_and_aimd_prevent_generation_failed(tmp_path):
    """4 concurrent 32K chats on omarchy-mlx stay within the 80K token budget
    (0 generation_failed) and tighten adaptively on an unexpected tighter cliff."""
    lock = threading.Lock()
    state = {"active": 0, "peak": 0, "oom": 0}

    class CliffEngine(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def do_GET(self):
            data = json.dumps({"object": "list", "data": [{"id": "Qwen4-35B-A3B-4bit"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            est = len(raw) // 4
            with lock:
                if state["active"] + est > 80_000 and state["active"] > 0:
                    state["oom"] += 1
                    err = b'{"error":{"message":"generation_failed: VK_ERROR_OUT_OF_DEVICE_MEMORY"}}'
                    self.send_response(500)
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return
                state["active"] += est
                state["peak"] = max(state["peak"], state["active"])
            try:
                time.sleep(0.06)
                sse = (
                    b'data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,'
                    b'"delta":{"content":"ok"},"finish_reason":null}]}\n\n'
                    b'data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,'
                    b'"delta":{},"finish_reason":"stop"}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(sse)))
                self.end_headers()
                self.wfile.write(sse)
            finally:
                with lock:
                    state["active"] -= est

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), CliffEngine)
    with serving(srv) as url:
        splice = Splice(load_router(_make_mlx_route(tmp_path, url)))
        bodies = [
            {"model": "Qwen4-35B-A3B-4bit",
             "messages": [{"role": "user", "content": f"doc{i} " + ("abcd " * 26_000)}],
             "max_tokens": 16}
            for i in range(4)
        ]

        def run_one(body):
            out: list[str] = []
            splice.stream(body, out.append)
            return out

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(run_one, bodies))
        assert all(frames and frames[-1] == "data: [DONE]\n\n" for frames in results)
        assert state["oom"] == 0
        assert state["peak"] <= 80_000


def test_cross_family_parity_chat_stream_fast_events():
    """Fast single-line and multi-line SSE framing preserves exact bytes."""
    stream = (
        b": keep-alive\n\n"
        b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
        b'event: note\r\ndata: {"choices":[{"delta":{"content":"b"}}]}\r\n\r\n'
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        b"data: [DONE]\n\n"
    )

    class _FakeHeaders:
        def get_content_type(self):
            return "text/event-stream"

    class _FakeResp:
        headers = _FakeHeaders()

        def __init__(self, data: bytes):
            self._bio = BytesIO(data)

        def read1(self, limit: int = -1) -> bytes:
            return self._bio.read1(limit)

    relayed = b"".join(chat_stream.relay(_FakeResp(stream), "mlx"))
    assert relayed == stream


def test_cross_family_parity_fast_sse_frame_only_choice_zero():
    """The zero-reencode fast path must accept exactly the frames the
    legacy relay would emit: one choice, at index 0. Multi-choice or
    index!=0 frames must fall back to re-encoding (which keeps only
    choices[0]), or the fast path would forward choices the legacy
    path drops — a cross-family parity break."""
    from hccomposer.splice_server import _fast_sse_delta_frame

    clean = (
        b'{"id":"c1","object":"chat.completion.chunk","created":1,'
        b'"model":"m","choices":[{"index":0,'
        b'"delta":{"content":"hi"},"finish_reason":null}]}'
    )
    assert _fast_sse_delta_frame(json.loads(clean))

    multi = (
        b'{"id":"c1","object":"chat.completion.chunk","created":1,'
        b'"model":"m","choices":['
        b'{"index":0,"delta":{"content":"hi"},"finish_reason":null},'
        b'{"index":1,"delta":{"content":"there"},"finish_reason":null}]}'
    )
    assert not _fast_sse_delta_frame(json.loads(multi))

    index_one = (
        b'{"id":"c1","object":"chat.completion.chunk","created":1,'
        b'"model":"m","choices":[{"index":1,'
        b'"delta":{"content":"hi"},"finish_reason":null}]}'
    )
    assert not _fast_sse_delta_frame(json.loads(index_one))


@pytest.mark.parametrize("second_index", [b'"index":1,', b'"\\u0069ndex":1,', b""])
def test_cross_family_parity_stream_multi_choice_normalizes_to_choice_zero(tmp_path: Path, second_index: bytes):
    """End-to-end regression: a multi-choice delta chunk takes the
    re-encoding path so the relayed stream matches what the legacy
    relay emits — choices[0] only, index forced to 0."""
    chunks: list[str] = []

    class MultiChoiceEngine(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            self.rfile.read(length)
            sse = (
                b'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
                b'"model":"Qwen4-35B-A3B-4bit","choices":['
                b'{"index":0,"delta":{"content":"hi"},"finish_reason":null},'
                b'{' + second_index + b'"delta":{"content":"there"},"finish_reason":null}]}\n\n'
                b'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
                b'"model":"Qwen4-35B-A3B-4bit","choices":[{"index":0,'
                b'"delta":{},"finish_reason":"stop"}]}\n\n'
                b"data: [DONE]\n\n"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)

        def do_GET(self):
            body = b'{"data":[{"id":"Qwen4-35B-A3B-4bit"}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MultiChoiceEngine)
    with serving(srv) as url:
        splice = Splice(load_router(_make_mlx_route(tmp_path, url)))
        splice.stream(
            {"model": "Qwen4-35B-A3B-4bit", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8},
            chunks.append,
        )
    assert len(chunks) == 3
    assert json.loads(chunks[0][5:])["choices"] == [
        {"index": 0, "delta": {"content": "hi"}, "finish_reason": None}
    ]
    assert chunks[-1] == "data: [DONE]\n\n"


def test_cross_family_parity_pool_fresh_connect_refusal_maps_to_route_error(tmp_path: Path, request):
    """A refused fresh-socket connect during pool acquisition must surface
    as RouteError(502) and invalidate the health cache, same as any other
    request failure — never a bare ConnectionRefusedError."""
    # Reserve the port without listening so another test cannot claim it.
    probe = socket.socket()
    request.addfinalizer(probe.close)
    probe.bind(("127.0.0.1", 0))
    refused_port = probe.getsockname()[1]

    pool = _UpstreamPool()
    with pytest.raises(RouteError) as caught:
        pool.request(f"http://127.0.0.1:{refused_port}/v1/chat/completions", b"{}", {}, timeout=2.0)
    assert caught.value.status == 502

    url = f"http://127.0.0.1:{refused_port}"
    splice = Splice(load_router(_make_mlx_route(tmp_path, url)))
    # prime the cache directly: the dead endpoint cannot answer a live probe
    splice._health_cache = (time.monotonic(), {"mlx"})
    assert splice._health_cache is not None
    frames: list[str] = []
    with pytest.raises(RouteError) as caught:
        splice.stream(
            {"model": "Qwen4-35B-A3B-4bit", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8},
            frames.append,
        )
    assert caught.value.status == 502
    assert splice._health_cache is None  # invalidated by the acquisition failure
