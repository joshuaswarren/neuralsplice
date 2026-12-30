"""SandRunes slot scheduling, including the HTTP Router used by splice serve."""
import json
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler
from types import SimpleNamespace

import pytest

from hccomposer import discovery, sandrunes
from hccomposer.cli import _splice_needs_router
from hccomposer.egpu_health import DeviceHealth
from hccomposer.router import RouteError, load_router, make_server
from test_chat_passthrough import configure
from test_router import serving

WAIT = 5
CONFIG = {"max_inflight": 2, "unified_kv": True}
PROPS = {"total_slots": 2, "sandrune_multipliers": {"enabled_flags": {"radix_prefix": True}}}
L0 = {"oecp_version": "1.0", "engine": {"name": "sandrune", "version": "1.0.0"}, "supported_levels": [0],
      "models": [{"model_id": "coder", "exactness": {"rollback_strategy": "native_truncate",
                                                     "concurrency_exact": False}}]}
PING = b": keep-alive\n\n"
ROLE = b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
DELTA = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
DONE = b"data: [DONE]\n\n"


def chat(tail, word=" foo", tokens=32768):
    # Count units under the fixture's whitespace tokenizer.
    return {"model": "alias-coder", "stream": True,
            "messages": [{"role": "user", "content": word * (tokens - 1) + " " + tail}]}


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


def test_uncacheable_chat_displaces_only_the_oldest_hint():
    pool = sandrunes.SlotPool(2, share=True)
    older, newer = chat("one"), chat("two", " other")
    for body in (older, newer):
        with pool.chat(body, stream=True) as ready:
            ready()
    with pool.chat({"cache_prompt": False}, stream=True) as uncached:
        assert uncached is None
    with pool.chat(newer, stream=True) as warm, pool.chat(older, stream=True) as cold:
        assert warm is None and cold is not None


@pytest.mark.parametrize("count", [4, 8])
@pytest.mark.parametrize("tokens", [4096, 32768])
def test_late_chat_cannot_overtake_ready_prefix_followers(monkeypatch, count, tokens):
    pool = sandrunes.SlotPool(2, share=True)
    waiting = observe_wait(pool, monkeypatch)
    order = []

    def follower(i):
        with pool.chat(chat(str(i), " shared", tokens), stream=True) as ready:
            assert ready is None
            order.append(i)

    with ThreadPoolExecutor(count - 2) as threads:
        with pool.chat(chat("leader", " shared", tokens), stream=True) as generate:
            followers = []
            for i in range(1, count - 1):
                waiting.clear()
                followers.append(threads.submit(follower, i))
                assert waiting.wait(WAIT)
            # Force a late arrival before notified followers can reacquire the lock.
            with pool._changed:
                generate()
                with pool.chat(chat("late", " unrelated", 4096), stream=True):
                    order.append(count - 1)
        for future in followers:
            future.result(WAIT)
    assert order == list(range(1, count))


def test_interrupted_wait_drops_ticket(monkeypatch):
    pool = sandrunes.SlotPool(1, share=False)

    def interrupt(timeout=None):
        raise InterruptedError

    monkeypatch.setattr(pool._changed, "wait", interrupt)
    with pool.chat({}, stream=False), pytest.raises(InterruptedError), pool.chat({}, stream=False):
        pytest.fail("no slot was available")
    with pool.chat({}, stream=False):
        assert pool._active == 1


@pytest.mark.parametrize(("share", "stream"), [(False, True), (True, False)])
def test_two_independent_chats_overlap_but_third_waits_for_release(monkeypatch, share, stream):
    pool = sandrunes.SlotPool(2, share=share)
    waiting = observe_wait(pool, monkeypatch)
    barrier = threading.Barrier(3, timeout=WAIT)
    release = threading.Event()

    def request(i):
        with pool.chat(chat(str(i)), stream=stream) as ready:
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


def test_thermal_veto_after_sandrunes_wait_is_not_a_slot_grant(tmp_path, monkeypatch):
    with ExitStack() as stack:
        path, calls, _ = configure(tmp_path, stack, extra={"egpu_thermal_threshold": 0})
        config = json.loads(path.read_text())
        config["engines"]["apple"]["accelerator"] = {"external": True}
        path.write_text(json.dumps(config))
        level = 0
        monkeypatch.setattr("hccomposer.router_pool._worker_health", lambda url: DeviceHealth(level, 4096))
        router = load_router(path)
        pool = router._slots["apple"] = sandrunes.SlotPool(1, share=False)
        waiting = observe_wait(pool, monkeypatch)
        body = chat("queued", tokens=4)

        with ThreadPoolExecutor(1) as threads:
            with pool.exclusive():
                pending = threads.submit(router.complete_chat, body)
                assert waiting.wait(WAIT)
                level = 1
                router.probe_egpu_pool()
            with pytest.raises(RouteError, match="exceeds threshold 0") as error:
                pending.result(WAIT)
        assert error.value.status == 503
        assert not calls and not pool._active and not router._egpu_workers.active
        assert router.slot_telemetry.snapshot()["slot_admissions_total"] == 0

        level = 0
        router.probe_egpu_pool()
        router.complete_chat(body)
        stats = router.slot_telemetry.snapshot()
        assert len(calls) == stats["slot_admissions_total"] == 1
        assert stats["concurrent_agent_slots"] == 0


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
        stats = router.slot_telemetry.snapshot()
        assert stats["slot_admissions_total"] == 1 and stats["concurrent_agent_slots"] == 0
        assert stats["per_slot_tokens_per_second"] == {"apple": [None]}


UPSTREAM = {"default_generation_settings": {}, "total_slots": 2, "device": "Vulkan0"}
NANO = "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"


@pytest.mark.parametrize("upstream", [True, False])
@pytest.mark.parametrize("stream", [True, False])
def test_hybrid_waits_for_idle_checkpoint_not_first_delta(monkeypatch, upstream, stream):
    props = {**UPSTREAM, **({} if upstream else PROPS), "model_path": f"/models/{NANO}"}
    # Even an optimistic native_truncate advertisement cannot make GDP
    # states safe to copy from an active slot. Don't probe for it.
    monkeypatch.setattr(sandrunes, "_get_json", lambda url, timeout: {"/props": props}[url])
    config = {"max_inflight": 12} if upstream else CONFIG
    pool = sandrunes.probe("", "coder", config, 1, upstream=upstream)
    assert pool.width == 2 and pool.replay and not pool.share
    waiting = observe_wait(pool, monkeypatch)

    def sibling():
        with pool.chat(chat("sibling"), stream=stream) as ready:
            assert ready is None

    with ThreadPoolExecutor(1) as threads:
        with pool.chat(chat("leader"), stream=stream) as ready:
            assert ready is None
            other = threads.submit(sibling)
            assert waiting.wait(WAIT)
            with pool.chat(chat("independent", " bar"), stream=stream):
                assert not other.done()
            with pool.chat({**chat("cold"), "cache_prompt": False}, stream=stream):
                assert not other.done()
        other.result(WAIT)
    assert not pool._warm and not pool._prefilling and pool._active == 0


@pytest.mark.parametrize("upstream", [True, False])
def test_nano_replay_request_keeps_text_and_caller_options(tmp_path, monkeypatch, upstream):
    with ExitStack() as stack:
        path, calls, _ = configure(tmp_path, stack)
        config = json.loads(path.read_text())
        spec = config["engines"]["apple"]
        spec["aliases"].append("Mistral-5-Nano-95B-A7B")
        spec["llamacpp_slots" if upstream else "sandrunes_slots"] = {"max_inflight": 2}
        assert _splice_needs_router(config)
        path.write_text(json.dumps(config))
        monkeypatch.setattr(sandrunes, "_get_json", lambda url, timeout: UPSTREAM if upstream else PROPS)
        router = load_router(path)
        body = chat("tail")
        router.complete_chat(body)
        router.complete_chat({**body, "cache_prompt": False, "id_slot": 1})
        assert "cache_prompt" not in body
        # Pinned requests bypass pool admission; upstream llama.cpp is not SandRunes.
        assert router.slot_telemetry.snapshot()["slot_admissions_total"] == (0 if upstream else 1)
        assert calls == [{**body, "model": "coder", "stream": False, "cache_prompt": True},
                         {**body, "model": "coder", "stream": False, "cache_prompt": False, "id_slot": 1}]


def test_server_flavor_is_not_inferred_from_vulkan_or_owned_by(monkeypatch):
    models = {"data": [{"id": NANO, "owned_by": "llamacpp"}]}

    def get(url, timeout):
        if url == "/props":
            return props
        raise OSError("absent")

    props = UPSTREAM
    assert discovery.detect_family("", models, get=get) == "llamacpp"
    monkeypatch.setattr(sandrunes, "_get_json", get)
    assert sandrunes.probe("", NANO, {"max_inflight": 1}, 1, upstream=True).replay
    with pytest.raises(ValueError, match="sandrunes_slots"):
        sandrunes.probe("", NANO, CONFIG, 1)
    props = {**UPSTREAM, **PROPS}
    assert discovery.detect_family("", models, get=get) == "sandrune"
    with pytest.raises(ValueError, match="llamacpp_slots"):
        sandrunes.probe("", NANO, {"max_inflight": 1}, 1, upstream=True)
    with pytest.raises(ValueError, match="llamacpp_slots"):
        sandrunes.probe("", NANO, CONFIG, 1, upstream=True)


def test_cannot_declare_both_servers_on_one_route(tmp_path):
    with ExitStack() as stack:
        path, _, _ = configure(tmp_path, stack)
        config = json.loads(path.read_text())
        config["engines"]["apple"].update(llamacpp_slots={"max_inflight": 2}, sandrunes_slots=CONFIG)
        path.write_text(json.dumps(config))
        with pytest.raises(ValueError, match="choose only one"):
            load_router(path)


def test_four_slot_samples_reuse_lanes_and_exclude_unmeasured_chats(monkeypatch):
    now = 0.0
    monkeypatch.setattr(sandrunes, "time", SimpleNamespace(monotonic=lambda: now))
    telemetry = sandrunes.SlotTelemetry()
    with telemetry.admit("a") as first, telemetry.admit("a"), telemetry.admit("b") as other:
        assert telemetry.snapshot()["concurrent_agent_slots"] == 3
        first.tokens, other.tokens = 20, 30
        now += 1
    with telemetry.admit("a") as reused:
        reused.tokens = 40
        now += 3
    stats = telemetry.snapshot()
    assert stats["slot_admissions_total"] == 4 and stats["concurrent_agent_slots"] == 0
    assert stats["per_slot_tokens_per_second"] == {"a": [15, None], "b": [30]}
    assert stats["avg_tokens_per_second_per_slot"] == 22.5


def test_sandrunes_buffered_telemetry_uses_reported_output_only(tmp_path, monkeypatch):
    now = 1.0
    monkeypatch.setattr(sandrunes, "time", SimpleNamespace(monotonic=lambda: now))

    def answer(body):
        nonlocal now
        now += 2
        return {"choices": [{"message": {}}], "usage": {"completion_tokens": True, "prompt_tokens": 1000},
                "timings": {"predicted_n": 18}}

    with ExitStack() as stack:
        path, _, _ = configure(tmp_path, stack)
        router = load_router(path)
        router._slots["apple"] = sandrunes.SlotPool(2, share=False)
        monkeypatch.setattr("hccomposer.router.http_node", lambda **_: SimpleNamespace(call=answer))
        router.complete_chat(chat("test", tokens=4))
        assert router.slot_telemetry.snapshot()["per_slot_tokens_per_second"] == {"apple": [9]}


def test_stream_telemetry_requires_clean_done_and_counts_cumulative_usage_once():
    partial = b'data: {"timings":{"predicted_n":4}}\n\n'
    final = b'data: {"usage":{"completion_tokens":9}}\n\n'
    error = b'data: {"error":{"code":502}}\n\n'
    for tail, expected in (([], None), ([error, DONE], None), ([DONE], 9)):
        usage = sandrunes.SlotUsage()
        events = [PING, DELTA, partial, final, *tail]
        assert list(usage.relay(iter(events))) == events
        assert usage.tokens == expected


def test_oecp_telemetry_four_sandrunes_admissions(tmp_path, monkeypatch):
    now = 10.0
    monkeypatch.setattr(sandrunes, "time", SimpleNamespace(monotonic=lambda: now))
    counts = [20, 60, 30, 160]

    class Engine(BaseHTTPRequestHandler):
        def do_GET(self):
            replies = {"/props": {**PROPS, "total_slots": 4}, "/v1/models": {"data": [{"id": "coder"}]}}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(replies[self.path]).encode())

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            tokens = counts[body["seed"]]
            usage = {"choices": [], "usage": {"prompt_tokens": 4096, "completion_tokens": tokens}}
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(DELTA + b"data: " + json.dumps(usage).encode() + b"\n\n" + DONE)

    with ExitStack() as stack:
        path, _, _ = configure(tmp_path, stack, engine=Engine)
        route = json.loads(path.read_text())
        route["engines"]["apple"]["sandrunes_slots"] = {"max_inflight": 4}
        path.write_text(json.dumps(route))
        router = load_router(path)
        base = stack.enter_context(serving(make_server(router, "127.0.0.1", 0)))

        def telemetry():
            with urllib.request.urlopen(base + "/v1/telemetry", timeout=WAIT) as response:
                return json.load(response)

        assert telemetry()["concurrent_agent_slots"] == 0
        # Suspend all four generators after the first delta, holding the actual grants.
        streams = [router.stream_chat({**chat("test", tokens=4), "seed": i}) for i in range(4)]
        for stream in streams:
            stack.callback(stream.close)
            assert next(stream) == DELTA
        live = telemetry()
        assert live["concurrent_agent_slots"] == live["slot_admissions_total"] == 4
        assert live["avg_tokens_per_second_per_slot"] is None

        # Complete out of order at 1, 2, 3 and 4 seconds after the grants.
        for finished, index in enumerate((2, 0, 1, 3), 1):
            now += 1
            assert list(streams[index])[-1] == DONE
            assert telemetry()["concurrent_agent_slots"] == 4 - finished
        result = telemetry()
        assert result["slot_admissions_total"] == 4
        assert result["completion_tokens_total"] == sum(counts)
        assert result["per_slot_tokens_per_second"] == {"apple": [10, 20, 30, 40]}
        assert result["avg_tokens_per_second_per_slot"] == 25


@pytest.mark.parametrize(("count", "tokens"), [(2, 32768), (4, 4096), (8, 32768)])
def test_chats_through_door_wait_for_prefill_not_done(tmp_path, monkeypatch, count, tokens):
    # Keep the burst in one health-cache window even on a slow test runner.
    monkeypatch.setattr(sandrunes, "time", SimpleNamespace(monotonic=lambda: 0.0))
    gets, calls = [], []
    generate, finish = threading.Event(), threading.Event()
    followers = threading.Barrier(count - 1, timeout=WAIT)
    bodies = [chat(str(i), " shared", tokens) for i in range(count)]

    class Engine(BaseHTTPRequestHandler):
        def do_GET(self):
            gets.append(self.path)
            reply = {"/props": {**PROPS, "total_slots": count}, "/.well-known/oecp": L0,
                     "/v1/models": {"data": [{"id": "coder"}]}}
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
            else:
                followers.wait()  # All slots must fill before any stream finishes.
            self.wfile.write(DELTA)
            if leader:
                assert finish.wait(WAIT)
            self.wfile.write(DONE)

    with ExitStack() as stack, ThreadPoolExecutor(count - 1) as threads:
        path, _, _ = configure(tmp_path, stack, engine=Engine)
        route = json.loads(path.read_text())
        route["engines"]["apple"]["sandrunes_slots"] = {**CONFIG, "max_inflight": count}
        assert _splice_needs_router(route)
        path.write_text(json.dumps(route))
        router = load_router(path)
        waiting = observe_wait(router._slots["apple"], monkeypatch)
        door = stack.enter_context(serving(make_server(router, "127.0.0.1", 0)))

        def send(body):
            req = urllib.request.Request(door + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            return urllib.request.urlopen(req, timeout=WAIT)

        try:
            first = stack.enter_context(send(bodies[0]))
            assert first.read(len(PING + ROLE)) == PING + ROLE
            others = []
            for body in bodies[1:]:
                waiting.clear()
                others.append(threads.submit(send, body))
                assert waiting.wait(WAIT) and len(calls) == 1
            generate.set()
            assert first.read(len(DELTA)) == DELTA
            for other in others:
                with other.result(WAIT) as response:
                    assert response.read() == DELTA + DONE
        finally:
            generate.set()
            finish.set()
        assert first.read() == DONE
        assert len(calls) == count and all({**body, "model": "coder"} in calls for body in bodies)
        assert all(len(call["messages"][0]["content"].split()) == tokens for call in calls)
        assert gets == ["/props", "/.well-known/oecp", "/v1/models"]
