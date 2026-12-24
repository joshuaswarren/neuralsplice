"""What an OpenAI client sends to managed decode, against a real model.

From native/, after building ls-worker-llamacpp, ls-tokenizer and splice-core:

    python3 test_openai_live.py Qwen3-0.6B-Q4_K_M.gguf

Runs the public launcher on CPU with a 512-token context and checks the
request shapes chat clients and coding agents use: content parts, tool
turns, tools and tool calls (buffered and streamed), reasoning, max_completion_tokens,
and a prompt at or past the context.
"""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

N_CTX = 512
WEATHER = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
ASK = "What is the weather in Paris right now? Call the tool. /no_think"


def workers(session):
    """Pids of this session's model workers: a restart changes them."""
    found = []
    for proc in Path("/proc").iterdir():
        if proc.name.isdigit():
            try:
                argv = (proc / "cmdline").read_bytes().split(b"\0")
            except OSError:
                continue
            if b"ls-worker" in argv[0] and session.encode() in argv:
                found.append(int(proc.name))
    return sorted(found)


def main(model):
    session = f"openai-{os.getpid()}"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}/v1/"
    env = dict(os.environ, LS_LLAMACPP_CPU_BIN=str(Path("ls-worker-llamacpp").resolve()),
               LS_LLAMACPP_BIN="/nonexistent", CUDA_VISIBLE_DEVICES="", SPLICE_NO_PERSIST="1",
               LS_TOKENIZER_BIN=str(Path("ls-tokenizer").resolve()),
               SPLICE_CORE_BIN=str(Path("splice-core/zig-out/bin/splice-core").resolve()),
               PYTHONPATH=str(Path("..").resolve()))
    cmd = [sys.executable, "-m", "layersplice.splice_cli", "serve", "--model", str(Path(model).resolve()),
           "--port", str(port), "--session", session, "--n-ctx", str(N_CTX), "--splice-only"]

    def post(body):
        return urllib.request.Request(base + "chat/completions", json.dumps(body).encode(),
                                      {"Content-Type": "application/json"})

    def chat(expect=200, **body) -> dict:
        try:
            with urllib.request.urlopen(post(body), timeout=120) as r:
                assert expect == 200, (expect, r.read())
                return json.load(r)
        except urllib.error.HTTPError as e:
            reply = e.read()
            assert e.code == expect, (e.code, reply)
            return json.loads(reply)

    def stream(**body) -> list[dict]:
        with urllib.request.urlopen(post(dict(body, stream=True)), timeout=120) as r:
            frames = [line[6:].strip() for line in r if line.startswith(b"data: ")]
        assert frames.pop() == b"[DONE]"
        return [json.loads(frame) for frame in frames]

    with subprocess.Popen(cmd, env=env) as proc:
        try:
            deadline = time.monotonic() + 120
            while True:
                assert proc.poll() is None and time.monotonic() < deadline, session
                try:
                    with urllib.request.urlopen(base + "splice/ready", timeout=5) as r:
                        if json.load(r)["ready"] is True:
                            break
                except (urllib.error.URLError, ConnectionError):
                    pass
                time.sleep(.1)
            born = workers(session)
            assert born, "no worker found for the session"

            # content parts and a tool turn are what SDKs and agents send; both were 400 "bad json"
            plain = chat(messages=[{"role": "user", "content": "Say hi. /no_think"}], max_tokens=8)
            parts = chat(messages=[{"role": "user", "content": [{"type": "text", "text": "Say hi. /no_think"}]}],
                         max_tokens=8)
            assert parts["choices"][0]["token_ids"] == plain["choices"][0]["token_ids"], (plain, parts)
            history = [
                {"role": "user", "content": ASK},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {
                    "name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "18 C and sunny"},
            ]
            told = chat(messages=history, tools=WEATHER, max_tokens=48)["choices"][0]
            assert "18" in told["message"]["content"], told
            print("PASS content parts == plain string; a tool result turn is read")

            # tools reach the prompt, and the call comes back as tool_calls
            bare = chat(messages=[{"role": "user", "content": ASK}], max_tokens=64)
            called = chat(messages=[{"role": "user", "content": ASK}], tools=WEATHER, max_tokens=64)
            assert called["usage"]["prompt_tokens"] > bare["usage"]["prompt_tokens"] + 20, (bare, called)
            choice = called["choices"][0]
            call = choice["message"]["tool_calls"][0]
            assert choice["finish_reason"] == "tool_calls", choice
            assert call["type"] == "function" and call["id"] and call["function"]["name"] == "get_weather", call
            assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}, call
            assert "<tool_call>" not in (choice["message"].get("content") or ""), choice
            chunks = stream(messages=[{"role": "user", "content": ASK}], tools=WEATHER, max_tokens=64)
            deltas = [c["choices"][0]["delta"] for c in chunks]
            streamed = [d["tool_calls"] for d in deltas if d.get("tool_calls")]
            assert len(streamed) == 1 and streamed[0][0]["index"] == 0, deltas
            assert streamed[0][0]["function"] == call["function"], (streamed, call)
            assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls", chunks[-1]
            none = chat(messages=[{"role": "user", "content": ASK}], tools=WEATHER, tool_choice="none", max_tokens=16)
            assert "tool_calls" not in none["choices"][0]["message"], none
            print("PASS tools reach the prompt; tool_calls buffered == streamed:", call["function"])

            # thinking comes back beside the answer, not inside it, and reasoning_effort "none" turns it off
            sums = [{"role": "user", "content": "What is 2 plus 2? Answer in digits."}]
            thought = chat(messages=sums, max_tokens=400)["choices"][0]["message"]
            assert thought["reasoning_content"].strip() and "think>" not in thought["content"], thought
            deltas = [c["choices"][0]["delta"] for c in stream(messages=sums, max_tokens=400)]
            for key in ("reasoning_content", "content"):
                joined = "".join(d.get(key) or "" for d in deltas)
                assert joined.strip() == thought[key].strip(), (key, joined, thought)
            quick = chat(messages=sums, reasoning_effort="none", max_tokens=64)["choices"][0]["message"]
            assert not quick.get("reasoning_content") and "think>" not in quick["content"], quick
            print("PASS reasoning_content buffered == streamed; reasoning_effort none:", quick["content"].strip())

            # the limit name current OpenAI clients send
            short = chat(messages=[{"role": "user", "content": "Count to fifty."}], max_completion_tokens=3)
            assert short["usage"]["completion_tokens"] == 3 and short["choices"][0]["finish_reason"] == "length", short
            print("PASS max_completion_tokens")

            # a prompt past the context is the client's error and leaves the worker alone
            long = "hello world " * N_CTX
            refused = chat(expect=400, messages=[{"role": "user", "content": long}], max_tokens=4)
            assert refused["error"]["code"] == "context_length_exceeded", refused
            assert str(N_CTX) in refused["error"]["message"], refused
            # a prompt near the context generates up to it and stops with "length"
            near = chat(messages=[{"role": "user", "content": "hello world " * 220 + "Go on forever."}],
                        max_tokens=4096)
            usage = near["usage"]
            assert near["choices"][0]["finish_reason"] in ("length", "stop"), near["choices"][0]["finish_reason"]
            assert usage["prompt_tokens"] > 400 and usage["total_tokens"] <= N_CTX, usage
            after = chat(messages=[{"role": "user", "content": "Say hi. /no_think"}], max_tokens=8)
            assert after["choices"][0]["token_ids"] == plain["choices"][0]["token_ids"], after
            assert workers(session) == born, (born, workers(session))
            with urllib.request.urlopen(base + "splice/stats", timeout=5) as r:
                assert json.load(r)["respawn_fails"] == 0
            print("PASS over-context prompt is a 400; near-context prompt stops at the context; same worker:", born)
        finally:
            proc.terminate()


if __name__ == "__main__":
    main(sys.argv[1])
