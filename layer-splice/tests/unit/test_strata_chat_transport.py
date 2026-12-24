"""Real managed-door HTTP + tokenizer; replay chosen token IDs instead of loading GPU weights."""
import http.client
import json
import socket
import struct
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pytest

from layersplice import mailbox as mb
from layersplice.strata_tokenizer_srv import StrataTokenizer, _build_byte_tables, _ThreadingServer, make_handler

CORE = Path(__file__).resolve().parents[2] / "native/splice-core/zig-out/bin/splice-core"


def _supports_strata_chat() -> bool:
    # A zig-out binary that predates the chat transport exits on
    # "unknown arg --strata-chat"; probe it so a stale build skips instead
    # of failing both cases.
    probe = subprocess.run([CORE, "serve", "--strata-chat", "--probe-unknown-arg"],
                           capture_output=True, text=True, timeout=15)
    return "--strata-chat" not in probe.stderr


pytestmark = [
    pytest.mark.skipif(not CORE.is_file(), reason="build splice-core before the wire gate"),
    pytest.mark.skipif(CORE.is_file() and not _supports_strata_chat(),
                       reason="rebuild splice-core: this zig-out binary predates --strata-chat"),
]
TOOL = {"type": "function", "function": {"name": "read_code", "parameters": {"type": "object"}}}
CALL = "<tool_call>\n<function=read_code>\n</function>\n</tool_call>"


def wait_listening(port: int, proc: subprocess.Popen, timeout: float = 15.0) -> None:
    """Block until the door's port accepts a TCP connection.

    Popen returns before the child has bound --listen; under CI load the
    first POST can race the bind and take ConnectionRefused. A dead child
    fails fast with its exit code instead of a bare refused connect."""
    end = time.monotonic() + timeout
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"splice-core exited rc={proc.returncode} before listening")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            if time.monotonic() >= end:
                raise
            time.sleep(0.05)


def complete(port, body, stream):
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=12)) as conn:
        conn.request("POST", "/v1/chat/completions", json.dumps({"max_tokens": 200, **body, "stream": stream}),
                     {"Content-Type": "application/json"})
        r = conn.getresponse()
        assert r.status == 200, r.read()
        if not stream:
            c = json.load(r)["choices"][0]
            return c["message"], c["finish_reason"]
        frames = [line[5:].strip() for line in r if line.startswith(b"data:")]
        assert frames.pop() == b"[DONE]"
        msg, reason = {"role": "assistant", "content": "", "reasoning_content": ""}, None
        for frame in frames:
            c = json.loads(frame)["choices"][0]
            d = c["delta"]
            for key in ("content", "reasoning_content"):
                msg[key] += d.get(key) or ""
            if "tool_calls" in d:
                msg["tool_calls"] = d["tool_calls"]
                assert d["tool_calls"][0]["index"] == 0
            reason = c["finish_reason"] or reason
        return msg, reason


@contextmanager
def door(handler, detokenize, *flags):
    """The real door in front of `handler`'s tokenizer service. Yields its port and replay(text), which
    plays the worker for one request: it answers with those bytes and returns the prompt it was sent."""
    sess = "chat-http-" + uuid.uuid4().hex[:12]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    srv = _ThreadingServer(("127.0.0.1", 0), handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_port}"
    proc = subprocess.Popen([CORE, "serve", "--session", sess, "--listen", f"127.0.0.1:{port}",
                             "--chans", "drv2a:u32:1x4096;b2drv:u32:1x32", "--metacontroller", "off",
                             *flags, "--timeout", "8", "--template-url", base + "/apply-template",
                             "--detokenize-url", base + "/detokenize", "--tokenize-url", base + "/tokenize"])
    try:
        wait_listening(port, proc)
        with closing(mb.ChannelReader.open(sess, "drv2a", timeout_s=5)) as incoming, \
             closing(mb.ChannelWriter.attach(sess, "b2drv", timeout_s=5)) as outgoing:
            def replay(response, cut=False):
                """`cut`: max_tokens ends the reply, so the door never asks for the end-of-text token."""
                prompt = None
                for token in response.encode() if cut else [*response.encode(), 0]:
                    while True:
                        data, _, flags, _ = incoming.recv_frame(5_000_000_000)
                        if not flags & mb.FLAG_COMMIT:
                            break
                    if prompt is None:
                        prompt = detokenize([x[0] for x in struct.iter_unpack("=I", data)])
                    # Production workers return inline UTF-8 pieces; split every delimiter byte.
                    piece = struct.pack("=II64s", token, 1, bytes([token]))
                    outgoing.send_frame(piece, (1, 1, 18), 512 | (0 if token else 1 << 16), 5_000_000_000)
                return prompt

            yield port, replay
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        srv.shutdown()
        srv.server_close()
        th.join()
        mb.destroy(sess)


@pytest.mark.parametrize("stream", [False, True])
def test_two_turn_http_wire(tmp_path, stream):
    enc, _ = _build_byte_tables()
    file = tmp_path / "tokenizer.json"
    # Without a ByteLevel decoder, tokenizers joins the synthetic byte tokens with spaces.
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}
    file.write_text(json.dumps({
        "pre_tokenizer": byte_level, "decoder": byte_level,
        "model": {"type": "BPE", "vocab": {c: i for i, c in enc.items()}, "merges": []},
        "added_tokens": [],
    }))
    tok = StrataTokenizer(file)
    with door(make_handler(tok), tok.detokenize, "--strata-chat") as (port, replay), \
         ThreadPoolExecutor(max_workers=1) as pool:
        messages = [{"role": "user", "content": "Read the code"}]
        first = pool.submit(replay, "inspect</think>" + CALL)
        msg, reason = complete(port, {"messages": messages, "tools": [TOOL]}, stream)
        assert "read_code" in first.result() and reason == "tool_calls"
        assert msg["reasoning_content"] == "inspect" and not msg["content"]
        call, = msg["tool_calls"]
        assert json.loads(call["function"]["arguments"]) == {} and call["id"]
        messages.extend([msg, {"role": "tool", "tool_call_id": call["id"], "content": "code: 419"}])
        second = pool.submit(replay, "consider</think>419")
        answer, reason = complete(port, {"messages": messages}, stream)
        prompt = second.result()
        assert CALL in prompt and "<|im_start|>tool\ncode: 419" in prompt
        assert reason == "stop" and answer["content"] == "419" and answer["reasoning_content"] == "consider"


def ls_tokenizer(seen, *, old=False, refuses=False):
    """ls-tokenizer's wire contract, one token per byte. `old` is a build from before thinking_open.
    `refuses` answers /parse-chat with the 400 ls-tokenizer sends when llama.cpp's parser throws."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            thinks = body.get("reasoning_effort") != "none"
            if self.path == "/tokenize":
                out = {"tokens": list(body["content"].encode())}
            elif self.path == "/detokenize":
                out = {"content": bytes(body["tokens"]).decode()}
            elif self.path == "/apply-template":
                out = {"prompt": "ask<think>" if thinks else "ask<think></think>"}
                if not old:
                    out["thinking_open"] = thinks
            else:
                # What llama.cpp's Qwen4 parser does: the first closer counts, both parts lose their outer
                # white space, an empty thought has no field, and a call it cannot read is dropped.
                thought, close, text = body["content"].partition("</think>")
                if not close:
                    thought, text = "", thought
                message = {"role": "assistant", "content": body["content"] if old else text.strip()}
                if thought.strip() and not old:
                    message["reasoning_content"] = thought.strip()
                if body.get("tools") and CALL not in text:
                    message["content"] = message["content"].split("<tool_call>")[0]
                if CALL in text:
                    message.update(content="", tool_calls=[{"index": 0, "id": "c1", "type": "function",
                                                            "function": {"name": "read_code", "arguments": "{}"}}])
                out = {"message": message}
            raw = json.dumps(out).encode()
            self.send_response(400 if refuses and self.path == "/parse-chat" else 200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
    return Handler


@pytest.mark.parametrize("stream", [False, True])
def test_native_chat_splits_reasoning_and_tool_calls(stream):
    """RTX 3090 retest, 2026-12-23: the llama.cpp door sent thinking and calls to the client inside the answer."""
    seen = []
    ask = {"messages": [{"role": "user", "content": "7 times 13?"}]}
    with door(ls_tokenizer(seen), lambda ids: bytes(ids).decode()) as (port, replay), \
         ThreadPoolExecutor(max_workers=1) as pool:
        def turn(reply, **extra):
            worker = pool.submit(replay, reply)
            msg, reason = complete(port, {**ask, **extra}, stream)
            worker.result()
            return msg.get("reasoning_content") or "", msg["content"], reason, msg.get("tool_calls")

        assert turn("7*13=91</think>91") == ("7*13=91", "91", "stop", None)
        assert turn("91", reasoning_effort="none") == ("", "91", "stop", None)
        assert seen[-1][1].get("reasoning_effort", "none") == "none"
        thought, content, reason, calls = turn("look</think>" + CALL, tools=[TOOL])
        assert (thought, content, reason) == ("look", "", "tool_calls") and calls[0]["function"]["name"] == "read_code"
        # Tools offered, none called: the thinking still leaves the answer.
        assert turn("no need</think>91", tools=[TOOL]) == ("no need", "91", "stop", None)


@pytest.mark.parametrize("parser", ["plain", "refuses"])
@pytest.mark.parametrize("tools", [{}, {"tools": [TOOL]}])
@pytest.mark.parametrize("stream", [False, True])
def test_a_reply_cut_off_while_thinking_is_all_reasoning(stream, tools, parser):
    """max_tokens ends the reply before </think>. The parser finds no closed block: it returns the text as the
    answer or refuses it, and neither may hand the client half a thought as the answer."""
    thought = "7 times 10 is 70, and"
    ask = {"messages": [{"role": "user", "content": "7 times 13?"}], "max_tokens": len(thought), **tools}
    with door(ls_tokenizer([], refuses=parser == "refuses"), lambda ids: bytes(ids).decode()) as (port, replay), \
         ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(replay, thought, cut=True)
        msg, reason = complete(port, ask, stream)
        worker.result()
        assert (msg.get("reasoning_content"), msg["content"], reason) == (thought, "", "length")
        assert not msg.get("tool_calls")


@pytest.mark.parametrize("reply,thought,answer", [
    ("\n</think>\n\n91", "", "91"),  # the model had nothing to think about
    ("</think>91", "", "91"),
    ("7*13=91\n</think>\n\n", "7*13=91", ""),  # max_tokens ended it right after the block
    ("a</think>b</think>c", "a", "b</think>c"),
    ("<think>\n7*13=91\n</think>\n\n91", "7*13=91", "91"),  # a few models repeat the opener the prompt ends with
    # A call that is cut off or names no offered tool is not a call. The parser drops it; the client must still see it.
    ("look\n</think>\n\n<tool_call>\n<function=read_", "look", "<tool_call>\n<function=read_"),
    ("look\n</think>\n\nReading. <tool_call>\n<function=rm>\n</function>\n</tool_call>", "look",
     "Reading. <tool_call>\n<function=rm>\n</function>\n</tool_call>"),
    ("</think><tool_call>\n<function=read_", "", "<tool_call>\n<function=read_"),
])
@pytest.mark.parametrize("parser", ["plain", "refuses"])
@pytest.mark.parametrize("tools", [{}, {"tools": [TOOL]}])
@pytest.mark.parametrize("stream", [False, True])
def test_no_thinking_reaches_the_answer_and_no_text_is_lost(stream, tools, parser, reply, thought, answer):
    ask = {"messages": [{"role": "user", "content": "7 times 13?"}], **tools}
    with door(ls_tokenizer([], refuses=parser == "refuses"), lambda ids: bytes(ids).decode()) as (port, replay), \
         ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(replay, reply)
        msg, reason = complete(port, ask, stream)
        worker.result()
        assert reason == "stop" and not msg.get("tool_calls")
        # A stream sends the white space around the block as it comes.
        assert ((msg.get("reasoning_content") or "").strip(), msg["content"].strip()) == (thought, answer)


@pytest.mark.parametrize("stream", [False, True])
def test_a_tokenizer_from_before_thinking_open_keeps_the_text_whole(stream):
    with door(ls_tokenizer([], old=True), lambda ids: bytes(ids).decode()) as (port, replay), \
         ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(replay, "7*13=91</think>91")
        msg, reason = complete(port, {"messages": [{"role": "user", "content": "7 times 13?"}]}, stream)
        worker.result()
        assert (msg["content"], reason) == ("7*13=91</think>91", "stop") and not msg.get("reasoning_content")
