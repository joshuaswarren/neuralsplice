"""SandRunes slot scheduling, including the HTTP Router used by splice serve."""
import json
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler

import pytest

from hccomposer import sandrunes
from hccomposer.cli import _splice_needs_router
from hccomposer.router import RouteError, load_router, make_server
from test_chat_passthrough import configure
from test_router import serving

WAIT = 5
CONFIG = {"max_inflight": 2, "unified_kv": True}
PROPS = {"total_slots": 2, "sandrune_multipliers": {"enabled_flags": {"radix_prefix": True}}}
L0 = {"oecp_version": "1.0", "engine": {"name": "sandrune"}, "supported_levels": [0],
      "models": [{"model_id": "coder", "exactness": {"rollback_strategy": "native_truncate",
                                                     "concurrency_exact": False}}]}
PING = b": keep-alive\n\n"
ROLE = b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
DELTA = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
DONE = b"data: [DONE]\n\n"


def chat(tail, word=" foo"):
    # Exactly 32,768 units under the fixture's whitespace tokenizer.
    return {"model": "alias-coder", "stream": True,
            "messages": [{"role": "user", "content": word * 32767 + " " + tail}]}


@pytest.mark.parametrize("config", [True, {}, {"max_inflight": False}, {"max_inflight": 0},
                                    {**CONFIG, "unified_kv": "false"}, {**CONFIG, "typo": 1}])
def test_reject_invalid_slot_config(config):
    with pytest.raises(ValueError, match="sandrunes_slots"):
        sandrunes.probe("unused", "coder", config, 1)


def test_slot_count_is_not_an_oecp_level(monkeypatch):
    replies = {"/props": PROPS, "/.well-known/oecp": L0}
    monkeypatch.setattr(sandrunes, "_get_json", lambda url, timeout: replies[url])
    assert sandrunes.probe("", "coder", CONFIG, 1).share
    assert not sandrunes.probe("", "another", CONFIG, 1).share
    assert not sandrunes.probe("", "coder", {"max_inflight": 2}, 1).share
    for caps in ({**L0, "supported_levels": [False]}, {**L0, "engine": {}},
                 {**L0, "models": [{"model_id": "coder", "exactness": {"rollback_strategy": "checkpoint_replay"}}]}):
        replies["/.well-known/oecp"] = caps
        pool = sandrunes.probe("", "coder", CONFIG, 1)
        assert pool.width == 2 and not pool.share
    replies["/props"] = {**PROPS, "total_slots": 1}
    assert sandrunes.probe("", "coder", CONFIG, 1).width == 1
    for props in ({"total_slots": 2}, {**PROPS, "total_slots": True}):
        replies["/props"] = props
        with pytest.raises(ValueError, match="/props"):
            sandrunes.probe("", "coder", CONFIG, 1)


def test_legacy_http_slots_do_not_require_oecp(monkeypatch):
    def get(url, timeout):
        if url == "/props":
            return PROPS
        raise OSError("no L0")

    monkeypatch.setattr(sandrunes, "_get_json", get)
    pool = sandrunes.probe("", "coder", CONFIG, 1)
    assert pool.width == 2 and not pool.share


def test_hint_is_only_for_long_plain_cacheable_text():
    a, b = chat("one"), chat("two")
    key = sandrunes.prefix_hint(a)
    assert key and key == sandrunes.prefix_hint(b) != sandrunes.prefix_hint(chat("one", " bar"))
    for override in ({"messages": []}, {"cache_prompt": False}, {"tools": []}, {"lora": []},
                     {"messages": [{"role": "user", "content": []}]}, {"reasoning_effort": "low"}):
        assert sandrunes.prefix_hint({**a, **override}) is None
    assert not any(map(sandrunes.generating, [PING, ROLE, DONE, b'data: {"choices":[]}\n\n']))
    assert sandrunes.generating(DELTA)


def observe_wait(pool, monkeypatch):
    """Signal actual contention, not elapsed time or thread startup."""
    waited = threading.Event()
    wait = pool._changed.wait

    def notify_wait(timeout=None):
        waited.set()
        return wait(timeout)

    monkeypatch.setattr(pool._changed, "wait", notify_wait)
    return waited


def test_cancel_before_delta_promotes_follower_without_blocking_other_prefixes(monkeypatch):
    pool = sandrunes.SlotPool(2, share=True)
    waiting = observe_wait(pool, monkeypatch)

    def sibling():
        with pool.chat(chat("two"), stream=True) as ready:
            assert ready is not None
            ready()

    with ThreadPoolExecutor(1) as threads:
        with pool.chat(chat("one"), stream=True) as ready:
            assert ready is not None
            other = threads.submit(sibling)
            assert waiting.wait(WAIT)
            with pool.chat(chat("other", " bar"), stream=True) as unrelated:
                assert unrelated is not None
        other.result(WAIT)
    with pool.chat(chat("three"), stream=True) as warm:
        assert warm is None


def test_two_independent_chats_overlap_but_third_waits_for_release(monkeypatch):
    pool = sandrunes.SlotPool(2, share=False)
    waiting = observe_wait(pool, monkeypatch)
    barrier = threading.Barrier(3, timeout=WAIT)
    release = threading.Event()

    def request(i):
        with pool.chat(chat(str(i)), stream=i != 1) as ready:
            assert ready is None
            if i < 2:
                barrier.wait()
                assert release.wait(WAIT)

    with ThreadPoolExecutor(3) as threads:
        first, second = (threads.submit(request, i) for i in range(2))
        barrier.wait()
        third = threads.submit(request, 2)
        try:
            assert waiting.wait(WAIT) and not third.done()
        finally:
            release.set()
        for future in (first, second, third):
            future.result(WAIT)


def test_writer_precedes_late_chat_and_rechecks_quarantine(tmp_path, monkeypatch):
    with ExitStack() as stack, ThreadPoolExecutor(2) as threads:
        route, calls, _ = configure(tmp_path, stack)
        router = load_router(route)
        pool = router._slots["apple"] = sandrunes.SlotPool(2, share=False)
        waiting = observe_wait(pool, monkeypatch)

        def failed_erase():
            with router._holding("apple"), router._retry_lock:
                router._quarantined.add("apple")

        with router._chat_engine(chat("one")):
            writer = threads.submit(failed_erase)
            assert waiting.wait(WAIT)
            waiting.clear()
            late = threads.submit(router.complete_chat, chat("two"))
            assert waiting.wait(WAIT)
        writer.result(WAIT)
        with pytest.raises(RouteError, match="quarantined") as error:
            late.result(WAIT)
        assert error.value.status == 503 and not calls


@pytest.mark.parametrize("exclusive", [{"id_slot": 0}, {"n": 2}, {"parity": True}])
def test_exclusive_chat_preserves_caller_options(tmp_path, monkeypatch, exclusive):
    with ExitStack() as stack, ThreadPoolExecutor(1) as threads:
        route, calls, _ = configure(tmp_path, stack)
        router = load_router(route)
        pool = router._slots["apple"] = sandrunes.SlotPool(2, share=True)
        waiting = observe_wait(pool, monkeypatch)
        body = {**chat("pinned"), **exclusive, "cache_prompt": False}
        with router._chat_engine(chat("another")):
            pinned = threads.submit(router.complete_chat, body)
            assert waiting.wait(WAIT) and not calls
        pinned.result(WAIT)
        assert calls == [{**body, "model": "coder", "stream": False}]


def test_bad_post_releases_slot_and_invalidates_health(tmp_path, monkeypatch):
    with ExitStack() as stack:
        path, _, _ = configure(tmp_path, stack)
        router = load_router(path)
        pool = router._slots["apple"] = sandrunes.SlotPool(2, share=True)
        body = chat("error")

        def broken(url, data, timeout):
            assert isinstance(data, bytes)
            assert json.loads(data) == {**body, "model": "coder"}
            raise OSError("unreachable")

        monkeypatch.setattr("hccomposer.router.open_post", broken)
        with pytest.raises(RouteError, match="unreachable"):
            next(router.stream_chat(body))
        assert not pool.healthy(lambda: False)
        assert not pool._active and not pool._prefilling


def test_32k_pair_through_door_waits_for_prefill_not_done(tmp_path, monkeypatch):
    gets, calls = [], []
    generate, finish = threading.Event(), threading.Event()

    class Engine(BaseHTTPRequestHandler):
        def do_GET(self):
            gets.append(self.path)
            reply = {"/props": PROPS, "/.well-known/oecp": L0, "/v1/models": {"data": [{"id": "coder"}]}}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(reply[self.path]).encode())

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            leader = len(calls) == 1
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if leader:
                self.wfile.write(PING + ROLE)
                assert generate.wait(WAIT)
            self.wfile.write(DELTA)
            if leader:
                assert finish.wait(WAIT)
            self.wfile.write(DONE)

    with ExitStack() as stack, ThreadPoolExecutor(1) as threads:
        path, _, _ = configure(tmp_path, stack, engine=Engine)
        route = json.loads(path.read_text())
        route["engines"]["apple"]["sandrunes_slots"] = CONFIG
        assert _splice_needs_router(route)
        path.write_text(json.dumps(route))
        router = load_router(path)
        waiting = observe_wait(router._slots["apple"], monkeypatch)
        door = stack.enter_context(serving(make_server(router, "127.0.0.1", 0)))

        def send(tail):
            req = urllib.request.Request(door + "/v1/chat/completions", json.dumps(chat(tail)).encode(),
                                         {"Content-Type": "application/json"})
            return urllib.request.urlopen(req, timeout=WAIT)

        try:
            first = stack.enter_context(send("one"))
            assert first.read(len(PING + ROLE)) == PING + ROLE
            other = threads.submit(send, "two")
            assert waiting.wait(WAIT) and len(calls) == 1
            generate.set()
            assert first.read(len(DELTA)) == DELTA
            with other.result(WAIT) as second:
                assert second.read() == DELTA + DONE
        finally:
            generate.set()
            finish.set()
        assert first.read() == DONE
        assert calls == [{**chat(tail), "model": "coder"} for tail in ("one", "two")]
        assert all(len(call["messages"][0]["content"].split()) == 32768 for call in calls)
        assert gets == ["/props", "/.well-known/oecp", "/v1/models"]
