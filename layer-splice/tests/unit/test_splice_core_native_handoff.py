"""The door's switch to a faster native server, as a client sees it: the real door, with the test as its worker.

On an RTX 3090 one cold 240K prompt made a healthy worker look slower than llama-server, and the switch that followed
cut off the next request.
"""
import http.client
import json
import socket
import struct
import subprocess
import threading
import time
import uuid
from contextlib import closing, contextmanager

import pytest

from layersplice import mailbox as mb
from layersplice import splice_cli

CORE = splice_cli.find_splice_core()
pytestmark = pytest.mark.skipif(CORE is None, reason="no splice-core binary built")

TOKENS = 16  # the shortest answer the door judges the pace by
NATIVE_US = 20_000  # so a request may take 0.32 s
READS = 0.8  # seconds the worker spends on each prompt


def _work(prompts, replies, done):
    fresh = True
    while not done.is_set():
        try:
            flags = prompts.recv_frame(50_000_000)[2]
        except TimeoutError:
            continue
        if flags & mb.FLAG_COMMIT:
            fresh = True
            continue
        if fresh:
            time.sleep(READS)
            fresh = False
        replies.send_frame(struct.pack("=II64s", 111, 1, b"o"), (1, 1, 18), 512, 1_000_000_000)


@contextmanager
def _door():
    session = "door-handoff-" + uuid.uuid4().hex[:12]
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([CORE, "serve", "--session", session, "--listen", f"127.0.0.1:{port}",
                             "--chans", "drv2a:u32:1x1024;b2drv:u32:1x32", "--metacontroller", "off",
                             "--native-us-per-token", str(NATIVE_US), "--timeout", "20"], stderr=subprocess.DEVNULL)
    done = threading.Event()
    try:
        end = time.monotonic() + 15
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                break
            except OSError:
                assert proc.poll() is None and time.monotonic() < end, "the door never listened"
                time.sleep(0.05)
        with closing(mb.ChannelReader.open(session, "drv2a", timeout_s=5)) as prompts, \
             closing(mb.ChannelWriter.attach(session, "b2drv", timeout_s=5)) as replies:
            worker = threading.Thread(target=_work, args=(prompts, replies, done))
            worker.start()
            try:
                yield port, proc
            finally:
                done.set()
                worker.join()
    finally:
        proc.kill()
        proc.wait()
        mb.destroy(session)


def _ask(port, n_prompt, stream=False, tokens=TOKENS):
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=20)) as conn:
        ask = {"prompt_token_ids": [1] * n_prompt, "max_tokens": tokens, "stream": stream}
        conn.request("POST", "/v1/completions", json.dumps(ask), {"Content-Type": "application/json"})
        reply = conn.getresponse()
        return reply.status, reply.read().decode()


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
def test_a_long_prompt_does_not_switch_engines(stream):
    with _door() as (port, proc):
        for _ in range(2):
            status, body = _ask(port, 600, stream)
            assert status == 200
            if stream:
                assert body.endswith("data: [DONE]\n\n")
            else:
                assert json.loads(body)["choices"][0]["text"] == "o" * TOKENS
        time.sleep(0.6)  # the door looks for a handoff every 0.25 s
        assert proc.poll() is None


def test_short_answers_do_not_switch_engines():
    """Reading even a short prompt outweighs a few tokens: four such answers used to add up to a switch."""
    with _door() as (port, proc):
        for _ in range(5):
            assert _ask(port, 3, tokens=4)[0] == 200
        time.sleep(0.6)
        assert proc.poll() is None


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
def test_a_slow_worker_still_switches_and_the_next_client_is_told(stream):
    with _door() as (port, proc):
        # The door judges an answer just after sending it, so a quick next request may still be served.
        for _ in range(4):
            status, body = _ask(port, 3, stream)
            if status != 200:
                break
        assert status == 503 and "retry" in body
        assert proc.wait(5) == splice_cli.NATIVE_HANDOFF


def test_a_connection_that_is_still_sending_holds_up_the_switch():
    with _door() as (port, proc):
        with closing(socket.create_connection(("127.0.0.1", port), timeout=20)) as late:
            assert _ask(port, 3)[0] == 200
            time.sleep(0.6)
            assert proc.poll() is None
            late.sendall(b"GET /health HTTP/1.1\r\nHost: door\r\n\r\n")
            assert late.recv(4096).startswith(b"HTTP/1.1 503")
        assert proc.wait(5) == splice_cli.NATIVE_HANDOFF


def test_a_client_that_keeps_retrying_does_not_hold_up_the_switch():
    """Every retry used to restart a 250 ms wait: the switch took its 5 s limit, then cut off the client it had."""
    with _door() as (port, proc):
        assert _ask(port, 3)[0] == 200
        start, told = time.monotonic(), 0
        while proc.poll() is None:
            assert time.monotonic() - start < 3, "still not switched"
            try:
                status, body = _ask(port, 3)
            except ConnectionRefusedError:
                break  # the door is gone
            assert status == 200 or (status == 503 and "retry" in body)
            told += status == 503
            time.sleep(0.15)  # with shorter pauses the old door sometimes got away
        assert told
        assert proc.wait(5) == splice_cli.NATIVE_HANDOFF


def test_a_silent_client_cannot_block_the_switch():
    with _door() as (port, proc):
        with closing(socket.create_connection(("127.0.0.1", port), timeout=20)):
            assert _ask(port, 3)[0] == 200
            assert proc.wait(10) == splice_cli.NATIVE_HANDOFF
