#!/usr/bin/env python3
"""ABBA benchmark for `splice-engine-door` in front of MLX-LM (18092 -> 18082).

Compares a baseline (stock) `splice-engine-door` binary against a candidate
binary across four workloads modeling M5 Max Linux MLX-LM (`Qwen4-35B-A3B-4bit`):

1. `hotpath_32k_sse`: Zero-sleep loopback HTTP/1.1 keep-alive streaming engine
   under 4 concurrent 32K-token (~131 KiB) streaming chat clients (true ABBA).
   Isolates raw door CPU/TCP/JSON/SSE overhead with byte-exact parity checks.
2. `32k_4_admission`: 4 concurrent 32K chats hitting an engine with an 80K-token
   KV cliff (2x32K succeeds, >80K returns HTTP 500 `generation_failed`), plus a
   tighter 48K-token cliff testing reactive AIMD clamp + pre-header retry.
3. `4k_4_shared_prefix`: 4 concurrent 4K streaming chats sharing a 3.5K system
   prompt against a prefix-caching engine (scaled M5 prefill timings, ABBA).
4. `4chat_mixed_priority`: 3x32K background chats + 1x4K `p0/interactive` chat
   arriving together (ABBA measuring interactive `p0` TTFT).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_port(port: int, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.01)
    raise RuntimeError(f"door on port {port} did not become ready")


class _DoorProc:
    def __init__(self, binary: Path, route: Path, extra_args: tuple[str, ...] = ()) -> None:
        self.port = _free_port()
        self.proc = subprocess.Popen(
            [str(binary), str(route), "127.0.0.1", str(self.port), *extra_args],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _wait_port(self.port)

    def __enter__(self) -> int:
        return self.port

    def __exit__(self, *_: object) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)


def _stream_chat(
    port: int,
    body_bytes: bytes,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, float, float, bytes]:
    """Send one streaming POST /v1/chat/completions; return (status, ttft_ms, wall_ms, raw_body)."""
    req_headers = {"Content-Type": "application/json", "Connection": "close"}
    if headers:
        req_headers.update(headers)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    t0 = time.perf_counter()
    try:
        conn.request("POST", "/v1/chat/completions", body=body_bytes, headers=req_headers)
        resp = conn.getresponse()
        if resp.status != 200:
            raw = resp.read()
            wall = (time.perf_counter() - t0) * 1e3
            return resp.status, wall, wall, raw
        first = resp.readline()
        ttft = (time.perf_counter() - t0) * 1e3
        rest = resp.read()
        wall = (time.perf_counter() - t0) * 1e3
        return resp.status, ttft, wall, first + rest
    finally:
        conn.close()


def _make_prompt_body(model: str, system_text: str, user_text: str, stream: bool = True) -> bytes:
    return json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_text},
        ],
        "max_tokens": 64,
        "temperature": 0,
        "stream": stream,
    }).encode()


# ---------------------------------------------------------------------------
# Scenario 1: Zero-sleep pure door hot-path ABBA (4 concurrent 32K SSE chats)
# ---------------------------------------------------------------------------

def bench_hotpath_32k_sse(stock_bin: Path, opt_bin: Path, rounds: int) -> dict[str, Any]:
    frames = [
        f'data: {{"id":"c1","object":"chat.completion.chunk","choices":[{{"index":0,"delta":{{"content":"tok{i} "}}}}]}}\n\n'.encode()
        for i in range(64)
    ] + [b"data: [DONE]\n\n"]
    expected_stream = b"".join(frames)

    class FastKeepAliveEngine(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(n)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(expected_stream)))
            self.end_headers()
            self.wfile.write(expected_stream)
            self.wfile.flush()

        def log_message(self, *_: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), FastKeepAliveEngine)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory() as td:
            route = Path(td) / "route.json"
            route.write_text(json.dumps({
                "engines": {
                    "mlx": {
                        "url": f"http://127.0.0.1:{server.server_port}",
                        "model": "Qwen4-35B-A3B-4bit",
                        "max_inflight_tokens": 0,
                        "prefix_warmup": "off",
                    }
                }
            }))
            # 4 distinct 32K-token (~131 KiB) payloads so concurrency is 4-way.
            payloads = [
                _make_prompt_body("Qwen4-35B-A3B-4bit", f"sys-{i} " + ("abcd " * 200), f"q-{i} " + ("wxyz " * 26000))
                for i in range(4)
            ]

            def measure_arm(binary: Path, reps: int = 8) -> dict[str, float]:
                ttfts: list[float] = []
                walls: list[float] = []
                with _DoorProc(binary, route) as port:
                    # Warmup
                    st, _, _, raw = _stream_chat(port, payloads[0])
                    assert st == 200 and raw == expected_stream, f"parity mismatch: status={st}"

                    # 4 concurrent persistent HTTP/1.1 clients (matching OpenAI SDK / httpx / fetch).
                    def client_worker(idx: int) -> tuple[list[float], list[float]]:
                        c_ttfts: list[float] = []
                        c_walls: list[float] = []
                        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
                        body = payloads[idx]
                        try:
                            for _ in range(reps):
                                t0 = time.perf_counter()
                                conn.request("POST", "/v1/chat/completions", body=body,
                                             headers={"Content-Type": "application/json"})
                                resp = conn.getresponse()
                                first = resp.readline()
                                t1 = time.perf_counter()
                                rest = resp.read()
                                t2 = time.perf_counter()
                                assert resp.status == 200 and first + rest == expected_stream
                                c_ttfts.append((t1 - t0) * 1e3)
                                c_walls.append((t2 - t0) * 1e3)
                        finally:
                            conn.close()
                        return c_ttfts, c_walls

                    t_start = time.perf_counter()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                        for c_ttfts, c_walls in ex.map(client_worker, range(4)):
                            ttfts.extend(c_ttfts)
                            walls.extend(c_walls)
                    total_s = time.perf_counter() - t_start
                return {
                    "median_ttft_ms": statistics.median(ttfts),
                    "p95_ttft_ms": sorted(ttfts)[int(len(ttfts) * 0.95)],
                    "median_wall_ms": statistics.median(walls),
                    "req_s": (reps * 4) / total_s,
                }

            arm_a: list[dict[str, float]] = []
            arm_b: list[dict[str, float]] = []
            for r in range(rounds):
                order = ("A", "B") if r % 2 == 0 else ("B", "A")
                for tag in order:
                    res = measure_arm(stock_bin if tag == "A" else opt_bin)
                    (arm_a if tag == "A" else arm_b).append(res)

            a_ttft = statistics.median(x["median_ttft_ms"] for x in arm_a)
            b_ttft = statistics.median(x["median_ttft_ms"] for x in arm_b)
            a_wall = statistics.median(x["median_wall_ms"] for x in arm_a)
            b_wall = statistics.median(x["median_wall_ms"] for x in arm_b)
            a_rps = statistics.median(x["req_s"] for x in arm_a)
            b_rps = statistics.median(x["req_s"] for x in arm_b)
            return {
                "parity": "exact",
                "rounds": rounds,
                "stock_median_ttft_ms": round(a_ttft, 3),
                "opt_median_ttft_ms": round(b_ttft, 3),
                "ttft_speedup_x": round(a_ttft / b_ttft, 3) if b_ttft > 0 else None,
                "stock_median_wall_ms": round(a_wall, 3),
                "opt_median_wall_ms": round(b_wall, 3),
                "wall_speedup_x": round(a_wall / b_wall, 3) if b_wall > 0 else None,
                "stock_req_s": round(a_rps, 2),
                "opt_req_s": round(b_rps, 2),
                "throughput_speedup_x": round(b_rps / a_rps, 3) if a_rps > 0 else None,
            }
    finally:
        server.shutdown()


# ---------------------------------------------------------------------------
# Scenario 2: 32K/4 admission control (proactive 80K + reactive 48K AIMD)
# ---------------------------------------------------------------------------

def bench_32k_4_admission(stock_bin: Path, opt_bin: Path, kv_cliff_tokens: int) -> dict[str, Any]:
    lock = threading.Lock()
    state = {"active_tokens": 0, "peak_tokens": 0, "oom_hits": 0}

    class MlxKvCliffEngine(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            est_tokens = max(1, len(raw) // 4)
            with lock:
                if state["active_tokens"] + est_tokens > kv_cliff_tokens and state["active_tokens"] > 0:
                    state["oom_hits"] += 1
                    err = b'{"error":{"message":"generation_failed: VK_ERROR_OUT_OF_DEVICE_MEMORY"}}'
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return
                state["active_tokens"] += est_tokens
                state["peak_tokens"] = max(state["peak_tokens"], state["active_tokens"])
            try:
                # Scaled 32K prefill + decode (0.12s simulates 60s 32K/2 without stalling CI).
                time.sleep(0.12)
                sse = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(sse)))
                self.end_headers()
                self.wfile.write(sse)
            finally:
                with lock:
                    state["active_tokens"] -= est_tokens

        def log_message(self, *_: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), MlxKvCliffEngine)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory() as td:
            route = Path(td) / "route.json"
            # Plain route.json with ZERO extra knobs (matches m5-linux out-of-the-box!).
            route.write_text(json.dumps({
                "engines": {
                    "mlx": {
                        "url": f"http://127.0.0.1:{server.server_port}",
                        "model": "Qwen4-35B-A3B-4bit",
                    }
                }
            }))
            # 4 distinct 32K-token (~131 KiB) prompts.
            payloads = [
                _make_prompt_body("Qwen4-35B-A3B-4bit", f"doc-{i} " + ("abcd " * 600), f"req-{i} " + ("wxyz " * 25500))
                for i in range(4)
            ]

            def run_once(binary: Path) -> dict[str, Any]:
                with lock:
                    state["active_tokens"] = 0
                    state["peak_tokens"] = 0
                    state["oom_hits"] = 0
                with _DoorProc(binary, route) as port:
                    t0 = time.perf_counter()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                        results = [f.result() for f in [ex.submit(_stream_chat, port, p) for p in payloads]]
                    wall_ms = (time.perf_counter() - t0) * 1e3
                ok = sum(1 for st, _, _, _ in results if st == 200)
                failed = sum(1 for st, _, _, raw in results if st != 200 or b"generation_failed" in raw)
                return {
                    "ok": ok,
                    "failed": failed,
                    "peak_upstream_tokens": state["peak_tokens"],
                    "upstream_oom_hits": state["oom_hits"],
                    "wall_ms": round(wall_ms, 2),
                }

            return {
                "kv_cliff_tokens": kv_cliff_tokens,
                "stock": run_once(stock_bin),
                "opt": run_once(opt_bin),
            }
    finally:
        server.shutdown()


# ---------------------------------------------------------------------------
# Scenario 3: 4K/4 shared-prefix burst TTFT (single-flight prefix warmup)
# ---------------------------------------------------------------------------

def bench_4k_4_shared_prefix(stock_bin: Path, opt_bin: Path, rounds: int) -> dict[str, Any]:
    """Model M5 Max MLX-LM prefix cache: uncached 4K prefill = 120ms solo,
    240ms when 4 uncached prefills contend simultaneously (matching 6.357s ->
    12.507s); warm prefix hit = 12ms suffix prefill."""
    lock = threading.Lock()
    warm_prefixes: set[str] = set()
    active_uncached = [0]

    class PrefixCacheEngine(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            sys_msg = body["messages"][0]["content"]
            with lock:
                hit = sys_msg in warm_prefixes
                if not hit:
                    active_uncached[0] += 1
                    conc = active_uncached[0]
            if hit:
                time.sleep(0.012)
            else:
                # Wait briefly so simultaneous cold arrivals feel contention just like BatchGenerator.
                time.sleep(0.015)
                with lock:
                    conc = max(conc, active_uncached[0])
                # M5 curve: 1 uncached = 120ms, 4 concurrent uncached = ~240ms each.
                time.sleep(0.105 * (1.0 + 0.35 * (conc - 1)))
                with lock:
                    warm_prefixes.add(sys_msg)
                    active_uncached[0] -= 1
            sse = b'data: {"choices":[{"delta":{"content":"ans"}}]}\n\ndata: [DONE]\n\n'
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)

        def log_message(self, *_: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), PrefixCacheEngine)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory() as td:
            route = Path(td) / "route.json"
            route.write_text(json.dumps({
                "engines": {
                    "mlx": {
                        "url": f"http://127.0.0.1:{server.server_port}",
                        "model": "Qwen4-35B-A3B-4bit",
                        "family": "omarchy-mlx",
                    }
                }
            }))

            def measure_arm(binary: Path, round_id: int) -> dict[str, float]:
                with lock:
                    warm_prefixes.clear()
                    active_uncached[0] = 0
                shared_sys = f"round-{round_id} " + ("system prompt context token " * 550)
                payloads = [
                    _make_prompt_body("Qwen4-35B-A3B-4bit", shared_sys, f"User question {i}: summarize")
                    for i in range(4)
                ]
                with _DoorProc(binary, route) as port:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                        res = [f.result() for f in [ex.submit(_stream_chat, port, p) for p in payloads]]
                assert all(st == 200 for st, _, _, _ in res)
                ttfts = sorted(t for _, t, _, _ in res)
                return {
                    "first_ttft_ms": ttfts[0],
                    "mean_ttft_ms": statistics.mean(ttfts),
                    "p95_ttft_ms": ttfts[-1],
                }

            arm_a: list[dict[str, float]] = []
            arm_b: list[dict[str, float]] = []
            for r in range(rounds):
                order = ("A", "B") if r % 2 == 0 else ("B", "A")
                for tag in order:
                    res = measure_arm(stock_bin if tag == "A" else opt_bin, r * 2 + (0 if tag == "A" else 1))
                    (arm_a if tag == "A" else arm_b).append(res)

            a_mean = statistics.median(x["mean_ttft_ms"] for x in arm_a)
            b_mean = statistics.median(x["mean_ttft_ms"] for x in arm_b)
            a_first = statistics.median(x["first_ttft_ms"] for x in arm_a)
            b_first = statistics.median(x["first_ttft_ms"] for x in arm_b)
            return {
                "rounds": rounds,
                "stock_first_ttft_ms": round(a_first, 2),
                "opt_first_ttft_ms": round(b_first, 2),
                "first_ttft_speedup_x": round(a_first / b_first, 3),
                "stock_mean_4chat_ttft_ms": round(a_mean, 2),
                "opt_mean_4chat_ttft_ms": round(b_mean, 2),
                "mean_4chat_ttft_speedup_x": round(a_mean / b_mean, 3),
            }
    finally:
        server.shutdown()


# ---------------------------------------------------------------------------
# Scenario 4: Mixed 4-chat priority + 4K backfill alongside 32K background
# ---------------------------------------------------------------------------

def bench_4chat_mixed_priority(stock_bin: Path, opt_bin: Path, rounds: int) -> dict[str, Any]:
    """4x32K background chats + 1x4K p0/interactive chat hit a continuous-batching
    engine whose batcher admits up to 80K active tokens: a 4K interactive chat
    can backfill alongside 2x32K active (68K <= 80K) and jump ahead of queued
    32K background jobs instead of waiting behind them."""
    lock = threading.Lock()
    active_long = [0]

    class BatchBackfillEngine(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            is_long = len(raw) > 50_000
            if is_long:
                # 32K prefills contend on GPU compute when >2 arrive together.
                with lock:
                    active_long[0] += 1
                    conc = active_long[0]
                try:
                    time.sleep(0.16 * (1.0 + 0.5 * max(0, conc - 2)))
                finally:
                    with lock:
                        active_long[0] -= 1
            else:
                # 4K interactive chat runs in 25ms unless contending with >2 simultaneous 32K prefills!
                with lock:
                    conc = active_long[0]
                time.sleep(0.025 if conc <= 2 else 0.16 + 0.025)
            sse = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)

        def log_message(self, *_: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), BatchBackfillEngine)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory() as td:
            route = Path(td) / "route.json"
            route.write_text(json.dumps({
                "engines": {
                    "mlx": {
                        "url": f"http://127.0.0.1:{server.server_port}",
                        "model": "Qwen4-35B-A3B-4bit",
                        "family": "omarchy-mlx",
                        "prefix_warmup": "off",
                    }
                }
            }))
            long_payloads = [
                _make_prompt_body("Qwen4-35B-A3B-4bit", f"bg-{i} " + ("abcd " * 500), "wxyz " * 25500)
                for i in range(4)
            ]
            short_p0 = _make_prompt_body("Qwen4-35B-A3B-4bit", "short sys", "hi " * 3000)

            def measure_arm(binary: Path) -> float:
                with _DoorProc(binary, route) as port:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
                        bg_futs = [
                            ex.submit(_stream_chat, port, p, {"X-Darkhorse-Priority": "background"})
                            for p in long_payloads
                        ]
                        time.sleep(0.015)  # background 32Ks arrive just ahead
                        p0_fut = ex.submit(_stream_chat, port, short_p0, {"X-Darkhorse-Priority": "p0/interactive"})
                        st, p0_ttft, _, _ = p0_fut.result()
                        assert st == 200
                        for f in bg_futs:
                            assert f.result()[0] == 200
                        return p0_ttft

            arm_a: list[float] = []
            arm_b: list[float] = []
            for r in range(rounds):
                order = ("A", "B") if r % 2 == 0 else ("B", "A")
                for tag in order:
                    val = measure_arm(stock_bin if tag == "A" else opt_bin)
                    (arm_a if tag == "A" else arm_b).append(val)

            a_med = statistics.median(arm_a)
            b_med = statistics.median(arm_b)
            return {
                "rounds": rounds,
                "stock_p0_ttft_ms": round(a_med, 2),
                "opt_p0_ttft_ms": round(b_med, 2),
                "p0_ttft_speedup_x": round(a_med / b_med, 3),
            }
    finally:
        server.shutdown()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock-bin", type=Path, required=True)
    ap.add_argument("--opt-bin", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=4)
    args = ap.parse_args()

    out = {
        "hotpath_32k_sse": bench_hotpath_32k_sse(args.stock_bin, args.opt_bin, args.rounds),
        "admission_32k_4_80k_cliff": bench_32k_4_admission(args.stock_bin, args.opt_bin, 80_000),
        "admission_32k_4_48k_aimd_cliff": bench_32k_4_admission(args.stock_bin, args.opt_bin, 48_000),
        "shared_prefix_4k_4": bench_4k_4_shared_prefix(args.stock_bin, args.opt_bin, args.rounds),
        "mixed_4chat_p0_priority": bench_4chat_mixed_priority(args.stock_bin, args.opt_bin, args.rounds),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
