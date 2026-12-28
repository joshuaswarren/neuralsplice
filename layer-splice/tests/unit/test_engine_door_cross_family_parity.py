"""Cross-family exactness contract between the zig engine-door relay and the
Python clients that read its admission counters (/v1/splice/stats, composer's
router, splice doctor).

The standing finding: engine_door.zig handed the relay worker a pointer to
the handler's stack-local scheduler lease. After a head timeout the handler
detached the worker and released the lease on its own stack — the worker
kept reading/mutating freed memory (onFirstByte's prefill drop, AIMD
overload snapshots), and admission accounting could drift or corrupt a
later request living on that stack.

The door now transfers ownership into the relay instead of patching the
race: relayWithDeadlineEx takes the acquired lease by value at entry (the
handler never touches its copy again), copies it into the heap RelayShared,
releases the slot exactly once on every pre-spawn error path, and after the
worker spawns its exit is the only release — even when a head timeout
detached it, so the slot stays held while the abandoned upstream request
still consumes the engine.

The invariant test pins that contract on the zig source (no binary
needed); the integration test runs the exactness sequence on the wire when
splice-engine-door is built.
"""
import json
import re
import socket
import subprocess
import threading
import time
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

NATIVE = Path(__file__).resolve().parents[2] / "native/splice-core/src"
ENGINE_DOOR = (NATIVE / "engine_door.zig").read_text()
BINARY = Path(__file__).resolve().parents[2] / "native/splice-core/zig-out/bin/splice-engine-door"


def _window(start: str, end: str, text: str = ENGINE_DOOR) -> str:
    """Source between two unique anchors, whitespace-normalized for matching."""
    i = text.index(start)
    j = text.index(end, i)
    return re.sub(r"\s+", " ", text[i:j])


def test_cross_family_parity_lease_ownership_moves_into_the_relay():
    """The relay must own the lease on the heap, release it exactly once, and
    never accept a pointer into the handler's frame — the shape that made the
    old timeout path a use-after-scope."""
    # The lease lives in RelayShared by value with a CAS-guarded release, so
    # pre-spawn error paths and the worker exit can never double-count a slot.
    assert "lease: sched.Lease = .{}" in ENGINE_DOOR
    assert "lease_released: std.atomic.Value(bool) = .init(false)" in ENGINE_DOOR
    assert "cmpxchgStrong(false, true" in ENGINE_DOOR
    # Ownership moves in by value at relay entry; no pointer to the caller's
    # lease exists anywhere.
    assert "lease: sched.Lease," in ENGINE_DOOR
    assert "lease: ?*sched.Lease" not in ENGINE_DOOR
    assert "if (has_lease) &lease else null" not in ENGINE_DOOR
    # The handler hands over a value and lets go: no release defer, no
    # overload clamp on its stack copy after the call is entered.
    handler = _window("while (attempt < 3)", "const RelayPhase = enum")
    assert "defer if (has_lease)" not in handler
    assert "recordOverload(io" not in handler
    # The spawned worker's exit is the one release, and it runs while the
    # shared struct is still alive (registered before its destroy defer).
    thread = _window("fn relayThread", "const out = relayResponse")
    assert "var lease_ok = false" in thread
    assert "defer shared.releaseLease(io, lease_ok)" in thread
    order = [
        m.group(0)
        for m in re.finditer(r"defer shared\.releaseLease|defer shared\.release\(\);", thread)
    ]
    assert order == ["defer shared.release();", "defer shared.releaseLease"]
    # After a successful spawn the abandon path releases nothing: the slot
    # stays held until the detached worker's late exchange ends.
    tail = _window("permit = null; // worker owns the engine slot", "fn relayResponse")
    assert "releaseLease" not in tail and "eng.release" not in tail


def _spawn_door(tmp_path, handler_cls, engine_spec=None, args=()):
    engine = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=engine.serve_forever, daemon=True).start()
    spec = {"url": f"http://127.0.0.1:{engine.server_port}", "model": "qwen4-35b"}
    if engine_spec:
        spec.update(engine_spec)
    route = tmp_path / f"route-{engine.server_port}.json"
    route.write_text(json.dumps({"engines": {"mlx": spec}}))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen(
        [str(BINARY), str(route), "127.0.0.1", str(port), *args],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for _ in range(100):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                break
        except ConnectionRefusedError:
            time.sleep(0.02)
    return proc, engine, port


def _stats(port, key):
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", "/v1/splice/stats")
    adm = json.loads(conn.getresponse().read())["engines"][0]["admission"]
    conn.close()
    return adm[key]


def test_cross_family_parity_missing_response_head_does_not_repost(tmp_path):
    if not BINARY.exists():
        pytest.skip("build splice-engine-door first")

    received = []

    class DropAfterPost(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            # The engine saw the POST, but the door never sees a response.
            self.close_connection = True

        def log_message(self, *args):
            pass

    proc, engine, port = _spawn_door(tmp_path, DropAfterPost)
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        body = {"model": "qwen4-35b", "prompt": "only once", "stream": True}
        conn.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        assert response.status == 502
        response.read()
        assert received == [body]
    finally:
        conn.close()
        proc.terminate()
        proc.wait(timeout=5)
        engine.shutdown()
        engine.server_close()


@pytest.mark.parametrize("late_close", [False, True], ids=["late-head", "late-eof"])
def test_cross_family_parity_head_timeout_holds_the_slot_until_the_late_worker_ends(tmp_path, late_close):
    """The finding, end to end: a head timeout abandons the relay, the worker
    keeps the admission slot held while the silent upstream still holds the
    request, releases exactly once when the late exchange ends, and a follow-up
    request is admitted cleanly (no freed-stack lease, no double release)."""
    if not BINARY.exists():
        pytest.skip("build splice-engine-door first")

    answer = threading.Event()
    served = threading.Event()

    class SilentThenLate(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body["prompt"] == "slow":
                served.set()
                answer.wait(10)
                if late_close:
                    self.close_connection = True
                    return
            sse = b'data: {"choices":[{"delta":{"content":"late"}}]}\n\ndata: [DONE]\n\n'
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)

        def log_message(self, *args):
            pass

    proc, engine, port = _spawn_door(
        tmp_path, SilentThenLate,
        engine_spec={"max_inflight": 1, "prefix_warmup": "off"},
        args=["--head-timeout", "1"],
    )
    try:
        body = json.dumps({"model": "qwen4-35b", "prompt": "slow", "stream": True})

        def post():
            conn = HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
                resp = conn.getresponse()
                return resp.status, resp.read()
            finally:
                conn.close()

        # r1: head deadline abandons the relay with a 502 while the engine is silent.
        # The request itself is synchronous: it must be in flight before we can
        # require the fake engine to have seen it.
        assert post()[0] == 502
        assert served.is_set(), "r1 never reached the engine"
        deadline = time.monotonic() + 5
        while _stats(port, "active") != 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert _stats(port, "admitted_total") == 1
        # The slot stays held: admission stays honest while the abandoned
        # request still consumes the engine (the old code released here and
        # handed the worker a freed stack lease).
        assert _stats(port, "active") == 1

        # r2: with max_inflight=1 the held slot queues and times out — proof
        # the abandoned worker still owns the engine slot. The queue wait is
        # intentionally coupled to the same one-second head-timeout knob here,
        # so this assertion tracks the door's shipped admission behavior.
        assert post()[0] == 503
        assert _stats(port, "admitted_total") == 1, "the timed-out r2 must not have been admitted"

        # A late response and a transport failure must both release the slot.
        answer.set()
        deadline = time.monotonic() + 5
        while _stats(port, "active") != 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert _stats(port, "active") == 0
        assert _stats(port, "admitted_total") == 1
        assert _stats(port, "prefilling") == 0

        # The door is alive and admits cleanly afterwards (the old bug could
        # corrupt whatever later reused the handler's stack).
        assert proc.poll() is None
        body_ok = json.dumps({"model": "qwen4-35b", "prompt": "ok"})
        conn = HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("POST", "/v1/completions", body_ok, {"Content-Type": "application/json"})
        assert conn.getresponse().status == 200
        conn.close()
        deadline = time.monotonic() + 5
        while _stats(port, "active") != 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert _stats(port, "active") == 0
        assert _stats(port, "admitted_total") == 2
    finally:
        answer.set()
        proc.terminate()
        proc.wait(timeout=5)
        engine.shutdown()
        engine.server_close()
