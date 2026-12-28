"""Measure two exact 32K chats through :18092 against an idle SandRunes server.

Run once per route: python tools/bench_sandrunes_pair.py --model MODEL --engine http://127.0.0.1:8080
Only template/tokenizer probes and counter reads go directly to the engine.
No slot erasure: a new nonce separates trials. Needs room for both prompts AND outputs.
"""
import argparse
import json
import threading
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor

TARGET = 32768


def request(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    return urllib.request.Request(url, data, {"Content-Type": "application/json"})


def fetch(url, body=None):
    with urllib.request.urlopen(request(url, body), timeout=60) as response:
        return json.load(response)


def prompt(engine, nonce, word, tail):
    repeats = TARGET - 64
    for _ in range(5):
        text = nonce + word * repeats + "\nCount upward from " + tail + " until interrupted."
        messages = [{"role": "user", "content": text}]
        rendered = fetch(engine + "/apply-template", {"messages": messages})["prompt"]
        tokens = fetch(engine + "/tokenize", {"content": rendered, "add_special": True, "parse_special": True})["tokens"]
        if len(tokens) == TARGET:
            return messages
        repeats += TARGET - len(tokens)
        if not 0 < repeats < 2 * TARGET:
            break
    raise ValueError("could not calibrate an exact 32K chat for this tokenizer")


def stream(req, start):
    first = usage = None
    start.wait(timeout=10)
    sent = time.perf_counter()
    with urllib.request.urlopen(req, timeout=3600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            frame = json.loads(data)
            if frame.get("error"):
                raise ValueError(frame["error"])
            if frame.get("usage"):
                usage = frame["usage"]
            for choice in frame.get("choices", []):
                delta = choice.get("delta") or {}
                if first is None and (delta.get("content") or delta.get("reasoning_content")):
                    first = time.perf_counter()
        else:
            raise ValueError("stream closed without [DONE]")
    if first is None or not usage or usage.get("prompt_tokens") != TARGET:
        raise ValueError(f"missing delta or not an exact 32K chat: {usage}")
    return {"ttft_s": first - sent, "output": usage["completion_tokens"],
            "cached": usage.get("prompt_tokens_details", {}).get("cached_tokens")}


def pair(args, messages):
    url = args.door + "/v1/chat/completions"
    reqs = [request(url, {"model": args.model, "messages": chat, "max_tokens": args.max_tokens,
                          "temperature": 0, "stream": True, "cache_prompt": True,
                          "stream_options": {"include_usage": True}}) for chat in messages]

    def copied():
        return fetch(args.engine + "/props")["sandrune_multipliers"]["counters"]["radix_kv_copied_tokens"]

    before = copied()
    start = threading.Barrier(3)
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(stream, req, start) for req in reqs]
        sent = time.perf_counter()
        start.wait(timeout=10)
        rows = [job.result() for job in jobs]
        wall = time.perf_counter() - sent
    return {"chats": rows, "wall_s": wall, "output_tok_s": sum(r["output"] for r in rows) / wall,
            "radix_kv_copied_tokens": copied() - before}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default="http://127.0.0.1:8080")
    parser.add_argument("--door", default="http://127.0.0.1:18092")
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()
    for shared in (False, True):
        nonce = uuid.uuid4().hex
        messages = [prompt(args.engine, nonce, " apple", "1"),
                    prompt(args.engine, nonce, " apple" if shared else " blue", "2")]
        for wave in ("fresh", "repeat"):
            print(json.dumps({"shared": shared, "wave": wave, **pair(args, messages)}), flush=True)


if __name__ == "__main__":
    main()
