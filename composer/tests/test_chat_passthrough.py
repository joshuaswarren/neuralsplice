"""Generic chat passthrough: /v1/chat/completions forwards a served model to its
engine's native chat endpoint when no handoff block is configured."""
import http.client
import json
import threading
import time
import urllib.request
from contextlib import ExitStack, closing, contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import hccomposer.router as router_module
from hccomposer import chat_stream
from hccomposer.handoff import http_node
from hccomposer.router import RouteError, load_router, make_server
from test_router import serving

WAIT_S = 30  # only a broken relay waits this long

CHAT = {"model": "coder", "messages": [{"role": "user", "content": "implement the change"}], "max_tokens": 24}


@pytest.fixture
def stack() -> ExitStack:
    with ExitStack() as stack:
        yield stack


def chat_answer(text):
    return {"id": "chat-1", "object": "chat.completion", "created": 1, "model": "coder",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": "stop"}],
            "usage": {"total_tokens": 11}}


def configure(tmp_path, stack, extra=None, engine=None):
    calls = []

    class Engine(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(chat_answer("done")).encode())

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                return
            if self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": "coder"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, *args):
            pass

    engine_url = stack.enter_context(serving(ThreadingHTTPServer(("127.0.0.1", 0), engine or Engine)))
    plan = {"model": {"n_layers": 32, "n_heads": 32, "n_kv_heads": 8, "head_dim": 128, "kv_bytes_per_elem": 2},
            "engines": {"apple": {"prefill_s": [0, 0.0032, 0], "decode_s": [0.044, 0]}},
            "links": {},
            "modes": [{"type": "single", "engine": "apple"}]}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "ledger").mkdir()
    config = {"plan": "plan.json", "ledger": "ledger",
              "engines": {"apple": {"url": engine_url, "model": "coder", "aliases": ["alias-coder"]}}}
    config.update(extra or {})
    route = tmp_path / "route.json"
    route.write_text(json.dumps(config))
    return route, calls, engine_url


def test_chat_forwards_to_the_engine_that_serves_the_model(tmp_path, stack):
    route, calls, _ = configure(tmp_path, stack)
    router = load_router(route)
    answer = router.complete_chat(CHAT)
    assert answer["choices"][0]["message"]["content"] == "done"
    assert calls == [{"model": "coder", **CHAT, "stream": False}]


def test_chat_resolves_aliases(tmp_path, stack):
    route, calls, _ = configure(tmp_path, stack)
    router = load_router(route)
    answer = router.complete_chat({**CHAT, "model": "alias-coder"})
    assert answer["choices"][0]["message"]["content"] == "done"
    assert calls == [{"model": "coder", **CHAT, "stream": False}]


def test_chat_rejects_unknown_and_missing_models(tmp_path, stack):
    route, _, _ = configure(tmp_path, stack)
    router = load_router(route)
    with pytest.raises(RouteError) as err404:
        router.complete_chat({**CHAT, "model": "nobody"})
    assert err404.value.status == 404
    with pytest.raises(RouteError) as err400:
        router.complete_chat({**CHAT, "model": ""})
    assert err400.value.status == 400


def test_chat_keeps_the_handoff_model_exclusive_when_configured(tmp_path, stack):
    extra = {"handoff": {"planner": {"engine": "apple", "usd_per_million": 1},
                         "workers": {"quick": {"engine": "apple", "description": "routine", "usd_per_million": 0.5}},
                         "threshold": 0.9}}
    route, _, _ = configure(tmp_path, stack, extra=extra)
    router = load_router(route)
    with pytest.raises(RouteError) as err:
        router.complete_chat(CHAT)
    assert err.value.status == 404


def test_server_serves_chat_and_stream_frames(tmp_path, stack):
    route, calls, _ = configure(tmp_path, stack)
    router = load_router(route)
    url = stack.enter_context(serving(make_server(router, "127.0.0.1", 0)))
    body = json.dumps(CHAT).encode()
    req = urllib.request.Request(f"{url}/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        reply = json.load(r)
    assert reply["choices"][0]["message"]["content"] == "done"
    assert calls[-1]["messages"][0]["content"] == "implement the change"
    assert calls[-1]["stream"] is False

    # This engine ignores "stream" and answers in JSON, so the router frames the reply itself.
    stream = json.dumps({**CHAT, "stream": True}).encode()
    req = urllib.request.Request(f"{url}/v1/chat/completions", stream,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        text = r.read().decode()
    assert "chat.completion.chunk" in text and "[DONE]" in text


def test_server_accepts_chunked_request_bodies(tmp_path, stack):
    """Modern fetch clients send chunked bodies; the handler must decode them."""
    route, calls, _ = configure(tmp_path, stack)
    router = load_router(route)
    url = stack.enter_context(serving(make_server(router, "127.0.0.1", 0)))
    port = int(url.rsplit(":", 1)[1])
    body = json.dumps(CHAT)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.putrequest("POST", "/v1/chat/completions")
    conn.putheader("Content-Type", "application/json")
    conn.putheader("Transfer-Encoding", "chunked")
    conn.endheaders()
    conn.send(f"{len(body):x}\r\n".encode() + body.encode() + b"\r\n0\r\n\r\n")
    reply = conn.getresponse()
    parsed = json.loads(reply.read())
    assert reply.status == 200
    assert parsed["choices"][0]["message"]["content"] == "done"
    assert calls[-1]["messages"][0]["content"] == "implement the change"
    assert calls[-1]["stream"] is False


def _failing_engine(payload=b"boom", status=200):
    """An engine that answers /health but fails the chat POST in one specific way."""
    class Engine(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if payload is not None:
                self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                return
            if self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": "coder"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, *args):
            pass

    return Engine


@pytest.mark.parametrize("kwargs,why", [
    ({"status": 500}, "HTTP error"),
    ({"payload": b"<html>oops</html>"}, "unparseable JSON"),
    ({"payload": json.dumps({"error": {"message": "boom"}}).encode()}, "an error object"),
    ({"payload": None}, "a closed connection"),
])
def test_chat_maps_engine_failures_to_502(tmp_path, stack, kwargs, why):
    """A refused, 5xx, non-JSON or error-object engine reply is a 502, before any
    SSE headers go out; none of it is the caller's fault."""
    route, _, _ = configure(tmp_path, stack, engine=_failing_engine(**kwargs))
    router = load_router(route)
    with pytest.raises(RouteError) as err:
        router.complete_chat(CHAT)
    assert err.value.status == 502, why


def test_chat_stream_survives_a_reply_without_usage(tmp_path, stack):
    """A 200 without a usage block must still stream: the SSE frames carry
    usage: {} instead of dying after the headers are sent."""
    body = {k: v for k, v in chat_answer("done").items() if k != "usage"}
    route, _, _ = configure(tmp_path, stack, engine=_failing_engine(payload=json.dumps(body).encode()))
    router = load_router(route)
    url = stack.enter_context(serving(make_server(router, "127.0.0.1", 0)))
    req = urllib.request.Request(f"{url}/v1/chat/completions",
                                 json.dumps({**CHAT, "stream": True}).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        frames = [json.loads(line[6:]) for line in r.read().decode().splitlines()
                  if line.startswith("data: ") and line != "data: [DONE]"]
    assert frames[0]["choices"][0]["delta"] == {"role": "assistant", "content": "done"}
    assert frames[-1]["usage"] == {}


def chunk(delta, finish=None):
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    return b"data: " + json.dumps({"id": "up-7", "object": "chat.completion.chunk", "created": 5, "model": "coder",
                                   "choices": [choice]}).encode() + b"\n\n"


def _sse_engine(script, calls=None, content_type="text/event-stream; charset=utf-8"):
    """An engine that streams: `script(write)` produces the reply body."""
    class Engine(_failing_engine()):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if calls is not None:
                calls.append(body)
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.end_headers()
            script(self.wfile.write)

    return Engine


@contextmanager
def streaming(tmp_path, stack, engine, **body):
    """The route server's reply to a streaming chat request, before any of its body is read."""
    route, _, _ = configure(tmp_path, stack, engine=engine)
    router = load_router(route)
    url = stack.enter_context(serving(make_server(router, "127.0.0.1", 0)))
    with closing(http.client.HTTPConnection("127.0.0.1", int(url.rsplit(":", 1)[1]), timeout=WAIT_S)) as conn:
        conn.request("POST", "/v1/chat/completions", json.dumps({**CHAT, "stream": True, **body}))
        yield router, conn.getresponse()


def test_cross_family_parity_chat_stream_relays_the_engines_events_byte_for_byte(tmp_path, stack):
    """Tool-call indexes, heartbeats and the usage chunk only survive if nothing re-frames them. vLLM rejects
    stream_options without stream=true, so both must reach the engine."""
    calls = []
    sent = (b": keep-alive\n\n" + chunk({"role": "assistant", "content": ""})
            + chunk({"tool_calls": [{"index": 1, "id": "t", "function": {"name": "ls", "arguments": "{}"}}]})
            + b'event: note\r\ndata: {"x": 1}\r\n\r\n' + chunk({}, "tool_calls")
            + b'data: {"id": "up-7", "choices": [], "usage": {"total_tokens": 9}}\n\n' + b"data: [DONE]\n\n")
    engine = _sse_engine(lambda write: write(sent), calls)
    with streaming(tmp_path, stack, engine, model="alias-coder", stream_options={"include_usage": True}) as (_, reply):
        assert reply.status == 200
        assert reply.headers.get_content_type() == "text/event-stream"
        assert reply.read() == sent
    assert calls == [{**CHAT, "model": "coder", "stream": True, "stream_options": {"include_usage": True}}]


def test_chat_stream_delivers_a_delta_while_the_engine_is_still_generating(tmp_path, stack):
    seen = threading.Event()

    def script(write):
        write(chunk({"content": "first"}))
        write(chunk({"content": "second" if seen.wait(WAIT_S) else "the first delta was held back"}))
        write(chunk({}, "stop") + b"data: [DONE]\n\n")

    with streaming(tmp_path, stack, _sse_engine(script)) as (_, reply):
        assert b"first" in reply.readline()
        seen.set()
        assert b"second" in reply.read()


def test_chat_stream_frees_the_engine_when_the_client_leaves(tmp_path, stack):
    stopped = threading.Event()

    def script(write):
        try:
            while not stopped.wait(0.001):
                write(chunk({"content": "x" * 4096}))
        except OSError:
            stopped.set()

    try:
        with streaming(tmp_path, stack, _sse_engine(script)) as (router, reply):
            assert router._locks["apple"].locked()
            reply.readline()
            reply.close()
        assert stopped.wait(WAIT_S), "the engine kept generating for a client that left"
        assert router._locks["apple"].acquire(timeout=WAIT_S), "the engine stayed locked"
    finally:
        stopped.set()


@pytest.mark.parametrize("engine,why", [
    (_failing_engine(status=500), "HTTP error"),
    (_failing_engine(payload=b"<html>oops</html>"), "unparseable JSON"),
    (_failing_engine(payload=None), "a closed connection"),
    (_failing_engine(payload=json.dumps({"choices": [{"message": {}}]}).encode()), "a reply without an id"),
    (_sse_engine(lambda write: None), "no events"),
    (_sse_engine(lambda write: write(b"data: {\n\n")), "an unparseable event"),
    (_sse_engine(lambda write: write(b'data: {"error": {"message": "boom"}}\n\n')), "an error event"),
])
def test_chat_stream_that_fails_before_its_first_event_is_an_http_error(tmp_path, stack, engine, why):
    with streaming(tmp_path, stack, engine) as (router, reply):
        assert reply.status == 502, why
        assert json.loads(reply.read())["error"]["code"] == 502
    assert router._locks["apple"].acquire(timeout=WAIT_S)


def _cut_chunked(write):
    write(b"%x\r\n" % len(chunk({"content": "a"})) + chunk({"content": "a"}) + b"\r\nff\r\ndata: {")


class _Chunked(_sse_engine(_cut_chunked)):
    protocol_version = "HTTP/1.1"

    def end_headers(self):
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        super().end_headers()

    def do_GET(self):
        self.protocol_version = "HTTP/1.0"
        BaseHTTPRequestHandler.send_response(self, 200)
        BaseHTTPRequestHandler.end_headers(self)
        self.wfile.write(b'{"data": []}')


@pytest.mark.parametrize("engine", [
    _sse_engine(lambda write: write(chunk({"content": "a"}))),
    _sse_engine(lambda write: write(chunk({"content": "a"}) + b'data: {"cho')),
    _Chunked,
], ids=["no-done", "half-an-event", "cut-chunked-body"])
def test_chat_stream_that_breaks_off_ends_in_an_error_event(tmp_path, stack, engine):
    """The client must not mistake a truncated answer for a finished one, nor find a second status line in it."""
    with streaming(tmp_path, stack, engine) as (_, reply):
        first, error, rest = reply.read().split(b"\n\n")
    assert first + b"\n\n" == chunk({"content": "a"})
    assert json.loads(error.removeprefix(b"data: "))["error"]["code"] == 502
    assert rest == b""


def test_chat_stream_accepts_done_without_its_blank_line(tmp_path, stack):
    engine = _sse_engine(lambda write: write(chunk({}, "stop") + b"data: [DONE]"))
    with streaming(tmp_path, stack, engine) as (_, reply):
        assert reply.read() == chunk({}, "stop") + b"data: [DONE]\n\n"


def test_cross_family_parity_sse_relay_uses_the_original_read_buffer_and_preserves_wire_bytes():
    from email.message import Message

    # Split an event and a whitespace-only CRLF delimiter across reads. The
    # other two events share a read buffer, with no need to join or copy it.
    first = b'\n  \r\ndata: {"delta":"first"}\r\n \t'
    last = b'\r\ndata: {"delta":"[DONE] is text"}\n\n: heartbeat\n\ndata: [DONE]\n\nignored'
    headers = Message()
    headers["Content-Type"] = "text/event-stream"

    class Response:
        def __init__(self):
            self.headers = headers
            self.blocks = iter((first, last, b""))

        def read1(self, limit):
            return next(self.blocks)

    output = list(chat_stream.relay(Response(), "engine"))
    expected = first.removeprefix(b"\n  \r\n") + last.removesuffix(b"ignored")
    assert b"".join(output) == expected
    assert isinstance(output[1], memoryview) and output[1].obj is last
    assert isinstance(output[2], memoryview) and output[2].obj is last
    fragmented = Response()
    fragmented.blocks = iter([bytes((byte,)) for byte in first + last] + [b""])
    assert b"".join(chat_stream.relay(fragmented, "engine")) == expected


def test_chat_stream_bounds_one_event(tmp_path, stack, monkeypatch):
    monkeypatch.setattr(chat_stream, "MAX_REPLY", 512)
    sent = chunk({"content": "a"}) + b"data: " + b"x" * 600 + b"\n\ndata: [DONE]\n\n"
    with streaming(tmp_path, stack, _sse_engine(lambda write: write(sent))) as (_, reply):
        data = reply.read()
    assert b"oversized event" in data and b"xxx" not in data and b"[DONE]" not in data


def test_chat_on_a_quarantined_engine_is_a_503(tmp_path, stack):
    route, calls, _ = configure(tmp_path, stack)
    router = load_router(route)
    router._quarantined.add("apple")
    for call in (router.complete_chat, lambda body: next(router.stream_chat(body))):
        with pytest.raises(RouteError) as err:
            call(CHAT)
        assert err.value.status == 503
    assert calls == [] and not router._locks["apple"].locked()


def test_a_buffered_chat_gets_the_same_time_as_any_other_engine_call(tmp_path, stack, monkeypatch):
    """http_node's own default is 120 s, which failed long answers that /v1/completions allowed."""
    given = []
    monkeypatch.setattr(router_module, "http_node", lambda **options: given.append(options) or http_node(**options))
    route, _, _ = configure(tmp_path, stack)
    load_router(route).complete_chat(CHAT)
    assert router_module.TIMEOUT_S <= given[0]["timeout_s"] < router_module.TIMEOUT_S + 1


class SlowEngine(BaseHTTPRequestHandler):
    """Reads its prompt for 1.5 s, then answers in one piece, as a buffered engine does."""

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        time.sleep(1.5)
        answer = chat_answer("done")
        answer["choices"][0]["text"] = answer["content"] = "done"
        data = json.dumps(answer).encode()
        with suppress(OSError):  # the router gave up on the short prompt
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    def do_GET(self):
        data = json.dumps({"object": "list", "data": [{"id": "coder"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def _chat(size):
    return {"model": "coder", "messages": [{"role": "user", "content": "x" * size}]}


@pytest.mark.parametrize("ask", [
    lambda router, size: router.complete_chat(_chat(size)),
    lambda router, size: next(router.stream_chat(_chat(size))),
    lambda router, size: router._complete(router.endpoints["apple"], {"prompt": "x" * size}),
    lambda router, size: router._complete(router.endpoints["apple"], {"prompt": [1] * (size // 3)}),
], ids=["chat", "stream", "completions", "token ids"])
def test_a_long_prompt_outlasts_the_wait_a_short_one_gets(tmp_path, stack, monkeypatch, ask):
    """A 240K-token prompt can take longer than TIMEOUT_S to read, and a buffered engine is silent until it is done."""
    monkeypatch.setattr(router_module, "TIMEOUT_S", 0.4)
    route, _, _ = configure(tmp_path, stack, engine=SlowEngine)
    router = load_router(route)
    with pytest.raises((RouteError, OSError)):
        ask(router, 3)
    assert ask(router, 12_000)


def test_the_wait_for_a_long_prompt_is_bounded():
    # 240K tokens is about 1 MB of text. The slowest arm of the RTX 3090 retest would read that in 632 s.
    assert 632 * 2 < router_module._answer_timeout({"prompt": "x" * 983_040}) < router_module.MAX_TIMEOUT_S
    assert router_module._answer_timeout({"prompt": "x" * (32 << 20)}) == router_module.MAX_TIMEOUT_S
