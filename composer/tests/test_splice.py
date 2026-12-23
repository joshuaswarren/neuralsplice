"""Splice front door: one OpenAI port over the whole fabric.

Coverage: AUTO routing through the real planner, forced mode labels,
the injected SpecExecutor seam (Pillar 3), the same-tokens-first parity
mode, SSE streaming, /v1/splice/status and /v1/splice/plan, chat shape,
and error surfaces.
"""

import http.server
import json
import urllib.error
import urllib.request

import pytest

from hccomposer.router import RouteError, load_router
from hccomposer.splice_server import (
    SPLICE_MODEL,
    Splice,
    SpecLegs,
    SpecOutcome,
    load_splice,
)
from test_router import (
    PROMPT,
    SPEC,
    XKV,
    lab,  # noqa: F401  pytest fixture
    serving,
    tokens_for,
)


class FakeSpec:
    """A spec executor stand-in: deterministic token ids and text, and
    records the legs the door handed it."""

    def __init__(self, text: str, ids: list[int] | None = None):
        self.text = text
        self.ids = ids if ids is not None else [7, 8, 9]
        self.calls: list[tuple[SpecLegs, str, int]] = []

    def run(self, legs, prompt, max_tokens, on_text=None, logprobs=False):
        self.calls.append((legs, prompt, max_tokens))
        if on_text is not None:
            on_text(self.text)
        return SpecOutcome(list(self.ids), self.text,
                           logprobs=self._logprobs if logprobs else None)

    _logprobs: dict | None = None


def _splice_url(lab, spec=None):
    router = load_router(lab.root / "route.json")
    splice = Splice(router, spec=spec,
                    apply_template=lambda url, m: "templated-prompt")
    # the Python door is retired; call_splice dispatches on a Splice
    return splice, splice


def _route_file(lab):
    engines = {
        name: {"url": lab.urls[name], "model": f"qwen-{name}", "slot_dir": str(lab.root / "slots")}
        for name in lab.engines
    }
    (lab.root / "route.json").write_text(
        json.dumps({"plan": "plan.json", "ledger": "ledger", "engines": engines}))


def call_splice(url, body):
    if not isinstance(url, Splice):
        req = urllib.request.Request(
            f"{url}/v1/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())
    # the retired door mapped Splice errors to these statuses
    try:
        return 200, url.complete(body)
    except RouteError as error:
        detail = str(error)
        status = 503 if "executor" in detail or "runnable" in detail else 502
        return status, {"error": {"message": detail}}


def call_chat(url, body):
    req = urllib.request.Request(
        f"{url}/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_auto_routes_through_the_planner_to_the_best_single(lab):
    _route_file(lab)
    _, url = _splice_url(lab)
    status, reply = call_splice(url, {"model": SPLICE_MODEL, "prompt": PROMPT, "max_tokens": 8})
    assert status == 200
    assert reply["object"] == "text_completion"
    assert reply["splice"]["mode"] == "single:apple"  # apple decodes fastest
    assert reply["choices"][0]["text"].strip()
    # the fake engine really served it
    assert any(entry[1] == "complete" for entry in lab.log)


def test_a_forced_label_pins_the_mode(lab):
    _route_file(lab)
    _, url = _splice_url(lab)
    status, reply = call_splice(url, {"model": "single:b60", "prompt": PROMPT, "max_tokens": 4})
    assert status == 200
    assert reply["splice"]["mode"] == "single:b60"
    assert [e[0] for e in lab.log if e[1] == "complete"] == ["b60"]


def test_a_chat_reply_cut_mid_body_is_a_502(lab):
    _route_file(lab)
    lab.engines["b60"].fault = "complete-cut"
    splice, _ = _splice_url(lab)
    with pytest.raises(RouteError, match="IncompleteRead") as caught:
        splice.complete({"model": "single:b60", "messages": [{"role": "user", "content": PROMPT}], "max_tokens": 4})
    assert caught.value.status == 502


def test_sampling_params_reach_the_engine_body(lab):
    _route_file(lab)
    _, url = _splice_url(lab)
    status, reply = call_splice(url, {
        "model": "single:b60", "prompt": PROMPT, "max_tokens": 4,
        "temperature": 0, "top_p": 1, "stop": ["\n\n"], "seed": 7,
    })
    assert status == 200
    sent = [e[2] for e in lab.log if e[1] == "complete" and e[0] == "b60"]
    assert sent and sent[0]["temperature"] == 0 and sent[0]["stop"] == ["\n\n"]


def test_a_specfabric_mode_runs_the_injected_executor(lab):
    _route_file(lab)
    spec = FakeSpec("spec text", ids=[1, 2, 3, 4])
    splice, url = _splice_url(lab, spec=spec)
    assert splice._router._specfabric_executor is True
    status, reply = call_splice(url, {"model": SPEC, "prompt": PROMPT, "max_tokens": 4})
    assert status == 200
    assert reply["choices"][0]["text"] == "spec text"
    assert reply["token_ids"] == [1, 2, 3, 4]
    assert reply["splice"]["mode"] == SPEC
    legs, prompt, n = spec.calls[0]
    assert (legs.draft_url, legs.verify_url) == (lab.urls["b60"], lab.urls["apple"])
    # engine fields select door-side adapter kinds, not endpoint names
    assert (legs.draft_engine, legs.verify_engine) == ("", "")


def test_specfabric_stays_gated_without_an_executor(lab):
    _route_file(lab)
    _, url = _splice_url(lab)
    status, reply = call_splice(url, {"model": SPEC, "prompt": PROMPT, "max_tokens": 4})
    assert status == 503
    assert "SpecFabric has no executor" in reply["error"]["message"]


@pytest.mark.parametrize("label", ["single:apple", XKV])
@pytest.mark.parametrize("source", ["logids", "doorids"])
def test_parity_checks_observed_ids_against_an_independent_single_run(lab, label, source):  # noqa: F811
    _route_file(lab)
    lab.engines["apple"].fault = source
    _, url = _splice_url(lab)
    status, reply = call_splice(url, {"model": label, "prompt": PROMPT, "max_tokens": 4, "parity": True})
    assert status == 200
    assert reply["token_ids"] == list(range(4))
    assert reply["splice"]["parity"] == {
        "checked": True, "baseline": "single:apple", "match": True, "tokens": 4}
    assert sum(e[:2] == ("apple", "complete") for e in lab.log) == 2


def test_parity_mode_compares_spec_output_to_the_verify_baseline(lab):
    _route_file(lab)
    # the baseline: single:apple through FakeLlama, whose replies carry
    # token_ids [0..n) — parity compares observed ids
    baseline_text = "".join(f" {t}" for t in tokens_for("qwen3-4b", PROMPT, 8))
    spec = FakeSpec(baseline_text, ids=list(range(8)))
    _, url = _splice_url(lab, spec=spec)
    status, reply = call_splice(
        url, {"model": SPEC, "prompt": PROMPT, "max_tokens": 8, "parity": True})
    assert status == 200
    assert reply["splice"]["parity"]["checked"] is True
    assert reply["splice"]["parity"]["baseline"] == "single:apple"
    assert reply["splice"]["parity"]["match"] is True


def test_parity_compares_token_ids_not_text(lab):
    """Regression: identical text from different token ids must NOT
    report same-tokens parity."""
    _route_file(lab)
    baseline_text = "".join(f" {t}" for t in tokens_for("qwen3-4b", PROMPT, 8))
    spec = FakeSpec(baseline_text, ids=[9, 8])  # same text, different ids
    _, url = _splice_url(lab, spec=spec)
    status, reply = call_splice(
        url, {"model": SPEC, "prompt": PROMPT, "max_tokens": 8, "parity": True})
    assert reply["splice"]["parity"]["checked"] is True
    assert reply["splice"]["parity"]["match"] is False


def test_parity_is_unchecked_when_the_baseline_has_no_ids(lab):
    """Regression: a baseline that exposes no observed token ids
    reports unchecked — never a retokenized guess."""
    _route_file(lab)
    lab.engines["apple"].fault = "noids"
    baseline_text = "".join(f" {t}" for t in tokens_for("qwen3-4b", PROMPT, 8))
    spec = FakeSpec(baseline_text, ids=list(range(8)))
    _, url = _splice_url(lab, spec=spec)
    status, reply = call_splice(
        url, {"model": SPEC, "prompt": PROMPT, "max_tokens": 8, "parity": True})
    assert reply["splice"]["parity"]["checked"] is False
    assert "no token ids" in reply["splice"]["parity"]["reason"]


def test_parity_reads_ids_from_the_baseline_logprobs(lab):
    """A real llama.cpp baseline has no token_ids field — its ids ride
    choices[0].logprobs.content when the parity call asks for them."""
    _route_file(lab)
    lab.engines["apple"].fault = "logids"
    baseline_text = "".join(f" {t}" for t in tokens_for("qwen3-4b", PROMPT, 8))
    spec = FakeSpec(baseline_text, ids=list(range(8)))
    _, url = _splice_url(lab, spec=spec)
    status, reply = call_splice(
        url, {"model": SPEC, "prompt": PROMPT, "max_tokens": 8, "parity": True})
    assert status == 200
    assert reply["splice"]["parity"]["checked"] is True
    assert reply["splice"]["parity"]["match"] is True


def test_parity_is_unchecked_when_the_baseline_ids_are_malformed(lab):
    """Regression: a truthy-but-malformed baseline token_ids field
    reports unchecked — never a TypeError escaping _parity."""
    _route_file(lab)
    lab.engines["apple"].fault = "badids"
    baseline_text = "".join(f" {t}" for t in tokens_for("qwen3-4b", PROMPT, 8))
    spec = FakeSpec(baseline_text, ids=list(range(8)))
    _, url = _splice_url(lab, spec=spec)
    status, reply = call_splice(
        url, {"model": SPEC, "prompt": PROMPT, "max_tokens": 8, "parity": True})
    assert status == 200
    assert reply["splice"]["parity"]["checked"] is False


def test_parity_reports_a_mismatch_honestly(lab):
    _route_file(lab)
    spec = FakeSpec("different text")
    _, url = _splice_url(lab, spec=spec)
    status, reply = call_splice(
        url, {"model": SPEC, "prompt": PROMPT, "max_tokens": 8, "parity": True})
    assert reply["splice"]["parity"]["match"] is False


def test_prompt_text_skips_non_http_engines():
    """An in-process engine (url = file path) in the healthy set must not
    be asked for /apply-template — it has no HTTP surface, and a naive
    _post_json(url + "/apply-template") raises an uncaught ValueError."""
    class _EP:
        def __init__(self, url):
            self.url = url

    class _Router:
        endpoints = {"local": _EP("/models/weights.gguf"),
                     "remote": _EP("http://engine.test")}
        _specfabric_executor = False

        def _healthy_engines(self):
            return {"local", "remote"}

    seen = []
    splice = Splice(_Router(),
                    apply_template=lambda url, m: seen.append(url) or "templated")
    assert splice._prompt_text(
        {"messages": [{"role": "user", "content": "hi"}]}) == "templated"
    assert seen == ["http://engine.test"]


class FakeChatEngine(http.server.BaseHTTPRequestHandler):
    """A llama-server stand-in that serves the native chat endpoint with
    tool calling: records the requests it received and replies with a
    tool_call plus separated reasoning_content."""

    hits: list[dict] = []
    calls: list[dict] = []

    def do_GET(self):  # noqa: N802  http.server naming
        if self.path == "/v1/models":
            self._json({"data": [{"id": "qwen-chat", "object": "model"}]})
            return
        if self.path not in ("/health", "/v1/health"):
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"status": "ok"}')

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        if self.path == "/tokenize":
            self._json({"tokens": [1] * (len(body.get("content", "")) // 4 + 1)})
            return
        if self.path == "/v1/completions":
            # the flatten path's raw completion (a 404 here would send the
            # engine adapter's chat fallback, not the door's passthrough)
            self._json({
                "choices": [{"index": 0, "finish_reason": "stop",
                             "text": " flattened"}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2,
                          "total_tokens": 6},
            })
            return
        if self.path == "/v1/chat/completions":
            type(self).calls.append(body)
            self._json({
                "id": "chatcmpl-fake", "object": "chat.completion",
                "created": 1, "model": "qwen-chat",
                "choices": [{
                    "index": 0, "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "call_1", "type": "function",
                            "function": {"name": "read_file",
                                         "arguments": '{"path": "/tmp/x"}'},
                        }],
                        "reasoning_content": "the user wants a file read",
                    },
                }],
                "usage": {"prompt_tokens": 313, "completion_tokens": 35,
                          "total_tokens": 348},
            })
            return
        self.send_response(404)
        self.end_headers()

    def _json(self, payload: dict) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode())

    def log_message(self, *args) -> None:
        pass


def test_stream_sends_deltas_during_the_backend_call(lab):
    """Regression: frames reach the client before the spec backend
    returns, not buffered until it finishes."""
    _route_file(lab)
    events: list[str] = []
    spec = FakeSpec("streamed text")
    real_run = spec.run

    def wrapped(legs, prompt, max_tokens, on_text=None, logprobs=False):
        def emitting(t):
            events.append("emit")
            if on_text is not None:
                on_text(t)
        out = real_run(legs, prompt, max_tokens, emitting, logprobs=logprobs)
        events.append("backend-done")
        return out

    spec.run = wrapped  # type: ignore[method-assign]
    splice, _ = _splice_url(lab, spec=spec)
    sent: list[str] = []
    splice.stream({"model": SPEC, "prompt": PROMPT, "stream": True,
                   "max_tokens": 4},
                  lambda s: events.append("send") or sent.append(s))
    # a frame was delivered while the backend was still inside run()
    assert events.index("send") < events.index("backend-done")
    assert sent[-1] == "data: [DONE]\n\n"


def test_stream_options_null_is_schema_legal(lab):
    """Regression: stream_options: null is legal per the OpenAI schema
    (the field is nullable) — validate must not 400 a present-but-null
    value on either the complete or stream path."""
    _route_file(lab)
    spec = FakeSpec("null-opts text")
    splice, url = _splice_url(lab, spec=spec)
    body = {"model": SPEC, "prompt": PROMPT, "max_tokens": 4, "stream_options": None}
    status, reply = call_splice(url, body)
    assert status == 200
    assert reply["choices"][0]["text"] == "null-opts text"
    sent: list[str] = []
    splice.stream({**body, "stream": True}, sent.append)
    assert sent[-1] == "data: [DONE]\n\n"
    # null opts carry no include_usage, so no usage frame is emitted
    assert not any('"choices":[]' in s for s in sent)


def test_parity_on_an_xkv_split_reports_mode_and_checks(lab):
    """Regression: an xkv reply's `model` is the decode engine's model
    name, not a mode label — indexing modes with it KeyError'd every
    parity+xkv request into a 500. The mode field must name the mode,
    and parity must resolve it through the decided label."""
    _route_file(lab)
    lab.activate(XKV)
    _, url = _splice_url(lab)
    status, reply = call_splice(url, {
        "model": XKV, "prompt": PROMPT, "max_tokens": 8, "parity": True})
    assert status == 200
    assert reply["splice"]["mode"] == XKV
    assert "parity" in reply["splice"]
    assert "checked" in reply["splice"]["parity"]


def test_stream_sends_a_text_tail_the_executor_never_emitted(lab):
    """An executor may return text beyond what it pushed through
    on_text (a withheld stop-prefix flush, a final piece). The stream
    must send that tail rather than drop it."""
    _route_file(lab)

    class StingySpec:
        def run(self, legs, prompt, max_tokens, on_text=None, logprobs=False):
            if on_text is not None:
                on_text("streamed ")
            return SpecOutcome([1, 2], "streamed plus-tail")

    splice, _ = _splice_url(lab, spec=StingySpec())
    sent: list[str] = []
    splice.stream({"model": SPEC, "prompt": PROMPT, "stream": True,
                   "max_tokens": 4}, sent.append)
    deltas = [json.loads(line[5:])["choices"][0].get("text", "")
              for line in sent if line.startswith("data: {")]
    self_text = "".join(deltas)
    assert self_text == "streamed plus-tail"
    assert sent[-1] == "data: [DONE]\n\n"


def test_stream_does_not_double_send_when_executor_emits_all(lab):
    """The tail check must not resend text the executor already
    streamed — deltas stay exactly the emitted text."""
    _route_file(lab)
    splice, _ = _splice_url(lab, spec=FakeSpec("all of it"))
    sent: list[str] = []
    splice.stream({"model": SPEC, "prompt": PROMPT, "stream": True,
                   "max_tokens": 4}, sent.append)
    texts = [json.loads(line[5:])["choices"][0].get("text")
             for line in sent if line.startswith("data: {")]
    assert [t for t in texts if t] == ["all of it"]


def test_stream_options_must_be_an_object(lab):
    _route_file(lab)
    splice, _ = _splice_url(lab)
    with pytest.raises(RouteError):
        splice.complete({"model": "single:apple", "prompt": PROMPT,
                         "max_tokens": 4, "stream_options": "yes"})


def test_load_splice_ungates_only_with_a_spec(lab):
    _route_file(lab)
    no_spec = load_splice(lab.root / "route.json")
    assert no_spec._spec is None
    with_spec = load_splice(lab.root / "route.json", spec=FakeSpec("x"))
    assert with_spec._router._specfabric_executor is True


class FakeSpecDoor(http.server.BaseHTTPRequestHandler):
    """A spec-fabric front door stand-in: streams SSE frames and records
    whether the upstream request actually asked for a stream."""

    saw_stream = False

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        FakeSpecDoor.saw_stream = bool(body.get("stream"))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def chunk(payload: str) -> None:
            data = payload.encode()
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

        def frame(**choice):
            chunk("data: " + json.dumps({
                "object": "text_completion", "model": "specfabric",
                "choices": [choice]}) + "\n\n")

        frame(index=0, text="hel", finish_reason=None)
        frame(index=0, text="lo", finish_reason=None)
        frame(index=0, finish_reason="length")
        chunk("data: " + json.dumps({"object": "specfabric.meta",
                                     "token_ids": [5, 6]}) + "\n\n")
        chunk("data: [DONE]\n\n")
        self.wfile.write(b"0\r\n\r\n")

    def log_message(self, *a):
        pass


def test_http_spec_executor_streams_and_propagates_finish(lab):
    """Regression: the shipped --spec-url path must stream upstream
    deltas and carry the real finish_reason, not a buffered 'stop'."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeSpecDoor)
    base = lab.stack.enter_context(serving(server))

    from hccomposer.splice_server import HttpSpecExecutor

    executor = HttpSpecExecutor(base)
    deltas: list[str] = []
    outcome = executor.run(SpecLegs("d://x", "v://y"), "prompt", 4, deltas.append)
    assert FakeSpecDoor.saw_stream is True
    assert deltas == ["hel", "lo"]
    assert outcome.text == "hello"
    assert outcome.finish == "length"
    assert outcome.token_ids == [5, 6]
    FakeSpecDoor.saw_stream = False


def test_http_spec_executor_falls_back_to_json_replies(lab):
    """A door that answers plain JSON despite the stream flag still works."""

    class JsonDoor(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            data = json.dumps({
                "choices": [{"index": 0, "text": "whole", "finish_reason": "stop"}],
                "token_ids": [1, 2]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), JsonDoor)
    base = lab.stack.enter_context(serving(server))

    from hccomposer.splice_server import HttpSpecExecutor

    outcome = HttpSpecExecutor(base).run(SpecLegs("d://x", "v://y"), "prompt", 4)
    assert (outcome.text, outcome.finish, outcome.token_ids) == ("whole", "stop", [1, 2])


def test_spec_executor_rejects_incomplete_upstream_replies():
    """Regression: a stream cut before a finish frame/[DONE] and a
    non-SSE body that is not a completion are upstream failures, not
    empty/partial successes."""
    from io import BytesIO

    from hccomposer.splice_server import HttpSpecExecutor

    executor = HttpSpecExecutor("http://unused")
    truncated = (
        b'data: {"object":"text_completion",'
        b'"choices":[{"index":0,"text":"hel","finish_reason":null}]}\n\n')
    with pytest.raises(RouteError):
        executor._consume(BytesIO(truncated), None)
    with pytest.raises(RouteError):
        executor._consume(BytesIO(b"this is not a completion"), None)
    # a finish frame is a valid terminal even without a trailing [DONE]
    ending = (
        b'data: {"object":"text_completion",'
        b'"choices":[{"index":0,"text":"hel"}]}\n\n'
        b'data: {"object":"text_completion",'
        b'"choices":[{"index":0,"finish_reason":"length"}]}\n\n')
    outcome = executor._consume(BytesIO(ending), None)
    assert (outcome.text, outcome.finish) == ("hel", "length")


def test_spec_executor_meta_frame_carries_logprobs():
    """The fabric door's meta frame carries each committed token's top-2
    margin (logprobs) — the parity near-tie read needs it downstream of
    the executor, not only inside the fabric."""
    from io import BytesIO

    from hccomposer.splice_server import HttpSpecExecutor

    executor = HttpSpecExecutor("http://unused")
    lp = {"content": [{"id": 5, "logprob": -0.01,
                       "top_logprobs": [{"id": 5, "logprob": -0.01},
                                        {"id": 6, "logprob": -0.02}]}]}
    stream = (
        b'data: {"object":"text_completion",'
        b'"choices":[{"index":0,"text":"hel"}]}\n\n'
        b'data: {"object":"text_completion",'
        b'"choices":[{"index":0,"finish_reason":"length"}]}\n\n'
        b'data: {"object":"specfabric.meta","token_ids":[5],"logprobs":'
        + json.dumps(lp).encode() + b'}\n\n'
        b'data: [DONE]\n\n')
    outcome = executor._consume(BytesIO(stream), None)
    assert outcome.logprobs == lp
    # a meta frame without logprobs leaves the outcome None, not broken
    bare = (
        b'data: {"object":"text_completion",'
        b'"choices":[{"index":0,"finish_reason":"length"}]}\n\n'
        b'data: {"object":"specfabric.meta","token_ids":[5]}\n\n'
        b'data: [DONE]\n\n')
    assert executor._consume(BytesIO(bare), None).logprobs is None


def test_spec_executor_rejects_wrong_shaped_and_malformed_data():
    """Regression: parseable-but-wrong replies and malformed SSE
    data frames are 502s, never crashes or silent partial successes."""
    from io import BytesIO

    from hccomposer.splice_server import HttpSpecExecutor

    executor = HttpSpecExecutor("http://unused")
    for bad in (b"[]",
                b'{"choices": [null]}',
                b'{"choices": ["nope"]}',
                b'{"choices": 7}'):
        with pytest.raises(RouteError):
            executor._consume(BytesIO(bad), None)
    # a malformed data frame between valid ones must fail the whole reply
    poisoned = (
        b'data: {"object":"text_completion",'
        b'"choices":[{"index":0,"text":"hel"}]}\n\n'
        b'data: [1,2,3]\n\n'
        b'data: {"object":"text_completion",'
        b'"choices":[{"index":0,"finish_reason":"length"}]}\n\n'
        b'data: [DONE]\n\n')
    with pytest.raises(RouteError):
        executor._consume(BytesIO(poisoned), None)
    # unparseable data payloads fail too
    with pytest.raises(RouteError):
        executor._consume(BytesIO(
            b'data: {not json}\n\n'
            b'data: {"choices":[{"index":0,"finish_reason":"length"}]}\n\n'), None)
    # SSE comments and heartbeat lines are ignored, not treated as errors
    commented = (
        b': keep-alive\n\n'
        b'retry: 1000\n\n'
        b'data: {"object":"text_completion",'
        b'"choices":[{"index":0,"text":"hel"}]}\n\n'
        b'data: {"object":"text_completion",'
        b'"choices":[{"index":0,"finish_reason":"length"}]}\n\n')
    outcome = executor._consume(BytesIO(commented), None)
    assert (outcome.text, outcome.finish) == ("hel", "length")


def test_spec_executor_maps_error_codes_and_validates_metadata():
    """Regression: OpenAI-style string error codes and malformed
    metadata must become structured RouteErrors, not ValueError/TypeError
    escapes that disconnect the client."""
    from io import BytesIO

    from hccomposer.splice_server import HttpSpecExecutor

    executor = HttpSpecExecutor("http://unused")
    # string codes, nulls, Unicode digits and out-of-range numbers map to 502
    for code in (b'"server_error"', b'"rate_limit_exceeded"', b"null",
                 b"200", b"7", b"999", b'"' + b"5" * 5000 + b'"',
                 '"²"'.encode(), '"٤٢٩"'.encode()):
        frame = (b'data: {"error":{"code":' + code +
                 b',"message":"upstream failed"}}\n\n')
        with pytest.raises(RouteError) as raised:
            executor._consume(BytesIO(frame), None)
        assert raised.value.status == 502, code
    # real HTTP error codes pass through
    for code, want in ((b"429", 429), (b'"503"', 503)):
        frame = (b'data: {"error":{"code":' + code +
                 b',"message":"upstream failed"}}\n\n')
        with pytest.raises(RouteError) as raised:
            executor._consume(BytesIO(frame), None)
        assert raised.value.status == want, code
    # a meta frame must carry a real list of ints — falsy values like {}
    # or false are malformed too, only a missing key defaults to none
    for ids in (b'"boom"', b'{"0":1}', b'[1,"2"]', b'[true,false]', b'7',
                b'{}', b'false', b'null'):
        frame = (
            b'data: {"object":"text_completion",'
            b'"choices":[{"index":0,"finish_reason":"stop"}]}\n\n'
            b'data: {"object":"specfabric.meta","token_ids":' + ids +
            b'}\n\ndata: [DONE]\n\n')
        with pytest.raises(RouteError):
            executor._consume(BytesIO(frame), None)
    # and a non-SSE reply's token_ids are validated the same way —
    # before any text reaches on_text
    bad_reply = b'{"choices":[{"text":"hi","finish_reason":"stop"}],' \
                b'"token_ids":{}}'
    deltas: list[str] = []
    with pytest.raises(RouteError):
        executor._consume(BytesIO(bad_reply), deltas.append)
    assert deltas == []



def _header_spy(splice):
    """Replace instance `complete` with a recorder; returns captured headers."""
    captured: list = []

    def spy(body, on_text=None, headers=None):
        captured.append(headers)
        if on_text is not None:
            on_text("ok")
        return {
            "id": "spied", "model": "m", "created": 0,
            "choices": [{"index": 0, "text": "ok",
                         "message": {"role": "assistant", "content": "ok"},
                         "finish_reason": "stop"}],
            "usage": {}, "handoff": {}, "splice": {},
        }

    splice.complete = spy
    return captured


def test_stream_forwards_headers_to_handoff_complete(lab):
    _route_file(lab)
    splice, _ = _splice_url(lab)
    captured = _header_spy(splice)
    splice._router.uses_handoff = lambda model: True
    sent: list[str] = []
    splice.stream(
        {"model": "handoff", "messages": [{"role": "user", "content": "hi"}]},
        sent.append, headers={"x-session-id": "sess-1"})
    assert captured == [{"x-session-id": "sess-1"}]
    assert sent and sent[-1] == "data: [DONE]\n\n"


def test_stream_forwards_headers_to_complete_emit(lab):
    _route_file(lab)
    splice, _ = _splice_url(lab)
    captured = _header_spy(splice)
    sent: list[str] = []
    splice.stream({"model": "single:apple", "prompt": PROMPT, "max_tokens": 4},
                  sent.append, headers={"x-session-id": "sess-2"})
    assert captured == [{"x-session-id": "sess-2"}]


def test_specfabric_fallback_forwards_headers(lab):
    # A specfabric leg that fails before emitting falls back to a single
    # engine through self.complete — the request's session headers must
    # reach that delegation too.
    _route_file(lab)

    class Boom:
        def run(self, *args, **kwargs):
            raise RouteError(502, "spec leg dead")

    splice, _ = _splice_url(lab, spec=Boom())
    captured = _header_spy(splice)
    splice._decide = lambda prompt, max_tokens, model: {
        "mode": "specfabric:b60->apple via shm", "forced": False,
        "prompt_tokens": 3,
        "specfabric": {"draft": {"url": "http://d"},
                       "target": {"url": "http://t"}},
    }
    splice._router._best_single = lambda request, model, failed: "single:apple"
    # Call the unbound method so the real complete runs while its inner
    # self.complete resolves to the spy.
    result = Splice.complete(splice,
                             {"model": "auto", "prompt": PROMPT,
                              "max_tokens": 4},
                             headers={"x-session-id": "sess-3"})
    assert captured == [{"x-session-id": "sess-3"}]
    assert result["splice"]["fallback"]["from"] == "specfabric:b60->apple via shm"
