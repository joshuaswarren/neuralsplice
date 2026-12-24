"""End-to-end splice-core startup contract for the door argv the CLI builds.

The CLI's managed gate (splice_cli.main) exists to say BEFORE anything loads
what splice-core refuses at startup: --managed-decode replaces the drafter,
component arms, metacontroller and alt-target (native/splice-core/src/main.zig,
"the worker owns the drafter: a second one would only desync"). These tests
boot the real binary with the exact flag pairs, so the CLI gate can never
drift away from the door's actual contract the way the adaptive relaxation
on agent/rsi-links did.

Skipped unless a splice-core binary is found (SPLICE_CORE_BIN, PATH, or the
repo build at layer-splice/native/splice-core/zig-out/bin/splice-core).

Author-Model: local/selfforge-35b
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


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _core_args(meta: str) -> list:
    return [
        CORE, "serve",
        "--session", "door-contract",
        "--in", "w2d", "--out", "d2w",
        "--chans", "d2w:u32:1x64;w2d:fp32:1x64",
        "--listen", f"127.0.0.1:{_free_port()}",
        "--model", "m", "--engine", "llamacpp",
        "--metacontroller", meta,
        "--managed-decode",
    ]


def test_managed_decode_refuses_an_active_metacontroller():
    """The pair the relaxed CLI gate used to emit dies at startup, not after load."""
    p = subprocess.run(_core_args("adaptive"), capture_output=True, text=True, timeout=30)
    assert p.returncode == 1
    assert "--managed-decode replaces" in (p.stdout + p.stderr)


def test_managed_decode_starts_with_metacontroller_off():
    """The argv the current gate builds actually boots the door: the contract
    check passes and serve runs (bounded by the timeout below)."""
    p = subprocess.Popen(_core_args("off"), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    try:
        # Give the door a moment to pass the contract check; any refusal
        # exits(1) immediately, while a started door blocks in serve().
        try:
            rc = p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            rc = None
        assert rc is None, f"door exited early rc={rc}"
    finally:
        p.terminate()
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()


LIMIT = 0.6  # seconds, the door's --timeout below
PROGRESS = 56  # ABI.md: the header word a worker bumps after each prompt batch


@contextmanager
def _limited_door():
    """A door with that limit and no worker: yields its port and the worker's two channel ends."""
    session, port = "door-limit-" + uuid.uuid4().hex[:12], _free_port()
    proc = subprocess.Popen([CORE, "serve", "--session", session, "--listen", f"127.0.0.1:{port}",
                             "--chans", "drv2a:u32:1x64;b2drv:u32:1x32", "--metacontroller", "off",
                             "--timeout", str(LIMIT)], stderr=subprocess.DEVNULL)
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
            yield port, prompts, replies
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        mb.destroy(session)


def _work(prompts, replies, done, reads, reports, says):
    """Read the prompt for `reads` seconds, then answer with the letters of `says`, one per round."""
    def next_record():
        while not done.is_set():
            try:
                flags = prompts.recv_frame(50_000_000)[2]
            except TimeoutError:
                continue
            if not flags & mb.FLAG_COMMIT:
                return True
        return False

    if not next_record():
        return
    end = time.monotonic() + reads
    while time.monotonic() < end and not done.is_set():
        time.sleep(0.02)
        if reports:
            replies._v.put_u32(PROGRESS, replies._v.u32(PROGRESS) + 1)
    for i, letter in enumerate(says):
        if (i and not next_record()) or done.is_set():
            return
        replies.send_frame(struct.pack("=II64s", letter, 1, bytes([letter])), (1, 1, 18), 512, 1_000_000_000)


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
@pytest.mark.parametrize("reads, reports, says, answer", [
    (2.5 * LIMIT, True, b"okay", "okay"),
    (2.5 * LIMIT, False, b"okay", None),
    (0.5 * LIMIT, True, b"", None),
    (0.0, False, b"ok", None),
], ids=["reports a long prompt", "reads it in silence", "reports, then stalls", "stalls in its answer"])
def test_the_request_limit_as_a_client_sees_it(reads, reports, says, answer, stream):
    """At 240K tokens on an RTX 3090 a prompt outlasted the limit, and the client got a 504 from a healthy worker.
    The limit must wait for a worker that reports, and must still end every other request."""
    done = threading.Event()
    with _limited_door() as (port, prompts, replies):
        worker = threading.Thread(target=_work, args=(prompts, replies, done, reads, reports, says))
        worker.start()
        try:
            with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=20)) as conn:
                ask = {"prompt_token_ids": [1, 2, 3], "max_tokens": 4, "stream": stream}
                conn.request("POST", "/v1/completions", json.dumps(ask), {"Content-Type": "application/json"})
                reply = conn.getresponse()
                body = reply.read()
        finally:
            done.set()
            worker.join()
    if not stream:
        assert reply.status == (200 if answer else 504), body
        got = json.loads(body)
        assert got["choices"][0]["text"] == answer if answer else got == {"error": "deadline"}
        return
    # The status line left before the limit ran out, so an error has to arrive as an event.
    frames = [line[6:] for line in body.decode().splitlines() if line.startswith("data: ")]
    assert reply.status == 200 and frames.pop() == "[DONE]"
    events = [json.loads(frame) for frame in frames]
    choices = [event["choices"][0] for event in events if "choices" in event]
    text = "".join(choice["text"] for choice in choices)
    if answer:
        assert text == answer and choices[-1]["finish_reason"] == "length" and len(choices) == len(events)
    else:
        # What the worker did say arrives; nothing marks the reply as finished.
        assert text == ("" if reads else says.decode()) and not any(choice["finish_reason"] for choice in choices)
        assert events[-1]["error"]["type"] == "server_error"
