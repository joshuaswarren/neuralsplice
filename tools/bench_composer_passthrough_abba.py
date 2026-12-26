#!/usr/bin/env python3
"""ABBA benchmark for PR #2: composer MLX-LM passthrough fast-path + chat_stream.

Loads the exact stock `origin/main` implementations of `hccomposer.splice_server`
and `hccomposer.chat_stream` alongside the candidate modules and races them in
matched ABBA rounds over:

1. `mlx_4chat_passthrough`: 4 concurrent 4K streaming chats through `Splice`
   against an HTTP/1.1 mock MLX-LM server (where `/apply-template` and
   `/tokenize` return 404, matching stock `mlx_lm.server`). Measures real TTFT,
   wall latency, throughput, and eliminated 404/health calls.
2. `mlx_32k_4_cliff`: 4 concurrent 32K chats hitting an 80K-token KV cliff
   through `Splice` (stock fails `generation_failed`; candidate delivers 4/4 ok).
3. `chat_stream_sse_relay`: Pure `chat_stream.relay` throughput over 256-frame
   SSE streams (matched ABBA, byte-exact parity).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.server
import io
import json
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "composer/src"))

from hccomposer import augur, chat_stream as opt_chat_stream, handoff, http_limits, planner, router  # noqa: E402
from hccomposer import splice_server as opt_splice_server  # noqa: E402


def _load_stock_module(git_path: str, name: str, extra_globals: dict[str, Any]) -> types.ModuleType:
    src = subprocess.check_output(["git", "show", f"origin/main:{git_path}"], cwd=REPO, text=True)
    mod = types.ModuleType(name)
    mod.__package__ = "hccomposer"
    mod.__dict__.update(extra_globals)
    sys.modules[name] = mod
    exec(compile(src, f"origin/main:{git_path}", "exec"), mod.__dict__)
    return mod


def _make_route(td: Path, url: str) -> Path:
    plan = {
        "model": {"n_layers": 32, "n_heads": 32, "n_kv_heads": 8, "head_dim": 128, "kv_bytes_per_elem": 2},
        "engines": {"mlx": {"prefill_s": [0, 0.002, 0], "decode_s": [0.13, 0]}},
        "links": {},
        "modes": [{"type": "single", "engine": "mlx"}],
    }
    (td / "plan.json").write_text(json.dumps(plan))
    (td / "ledger").mkdir(exist_ok=True)
    path = td / "route.json"
    path.write_text(json.dumps({
        "plan": "plan.json",
        "ledger": "ledger",
        "engines": {
            "mlx": {
                "url": url,
                "model": "Qwen4-35B-A3B-4bit",
                "family": "omarchy-mlx",
            }
        },
    }))
    return path


def bench_mlx_4chat_passthrough(stock_mod: types.ModuleType, rounds: int) -> dict[str, Any]:
    frames = [
        f'data: {{"id":"c1","object":"chat.completion.chunk","created":1,"model":"Qwen4-35B-A3B-4bit","choices":[{{"index":0,"delta":{{"content":"tok{i} "}},"finish_reason":null}}]}}\n\n'.encode()
        for i in range(64)
    ] + [
        b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"Qwen4-35B-A3B-4bit","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
        b"data: [DONE]\n\n",
    ]
    sse_payload = b"".join(frames)
    lock = threading.Lock()
    stats_box = {"extra_http": 0}

    class StockMlxEngine(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def do_GET(self) -> None:
            with lock:
                stats_box["extra_http"] += 1
            data = json.dumps({"object": "list", "data": [{"id": "Qwen4-35B-A3B-4bit"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if self.path != "/v1/chat/completions":
                with lock:
                    stats_box["extra_http"] += 1
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse_payload)))
            self.end_headers()
            self.wfile.write(sse_payload)
            self.wfile.flush()

        def log_message(self, *_: object) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StockMlxEngine)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory() as td:
            route = _make_route(Path(td), f"http://127.0.0.1:{srv.server_port}")
            bodies = [
                {
                    "model": "Qwen4-35B-A3B-4bit",
                    "messages": [{"role": "user", "content": f"chat-{i} " + ("abcd " * 3200)}],
                    "max_tokens": 64,
                }
                for i in range(4)
            ]

            def measure(cls: type, reps: int = 8) -> dict[str, float]:
                with lock:
                    stats_box["extra_http"] = 0
                sp = cls(router.load_router(route))
                # Warmup
                warm: list[str] = []
                sp.stream(bodies[0], warm.append)
                assert warm[-1] == "data: [DONE]\n\n"
                with lock:
                    stats_box["extra_http"] = 0

                ttfts: list[float] = []
                walls: list[float] = []

                def run_one(body: dict[str, Any]) -> tuple[float, float]:
                    t0 = time.perf_counter()
                    first_t: list[float] = []
                    chunks: list[str] = []

                    def on_frame(s: str) -> None:
                        if not first_t:
                            first_t.append((time.perf_counter() - t0) * 1e3)
                        chunks.append(s)

                    sp.stream(body, on_frame)
                    wall = (time.perf_counter() - t0) * 1e3
                    assert chunks[-1] == "data: [DONE]\n\n" and len(chunks) == 66
                    return first_t[0], wall

                t_start = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    for _ in range(reps):
                        for ttft, wall in ex.map(run_one, bodies):
                            ttfts.append(ttft)
                            walls.append(wall)
                total_s = time.perf_counter() - t_start
                return {
                    "median_ttft_ms": statistics.median(ttfts),
                    "median_wall_ms": statistics.median(walls),
                    "req_s": (reps * 4) / total_s,
                    "extra_http": float(stats_box["extra_http"]),
                }

            arm_a: list[dict[str, float]] = []
            arm_b: list[dict[str, float]] = []
            for r in range(rounds):
                order = ("A", "B") if r % 2 == 0 else ("B", "A")
                for tag in order:
                    res = measure(stock_mod.Splice if tag == "A" else opt_splice_server.Splice)
                    (arm_a if tag == "A" else arm_b).append(res)

            a_ttft = statistics.median(x["median_ttft_ms"] for x in arm_a)
            b_ttft = statistics.median(x["median_ttft_ms"] for x in arm_b)
            a_wall = statistics.median(x["median_wall_ms"] for x in arm_a)
            b_wall = statistics.median(x["median_wall_ms"] for x in arm_b)
            a_rps = statistics.median(x["req_s"] for x in arm_a)
            b_rps = statistics.median(x["req_s"] for x in arm_b)
            return {
                "rounds": rounds,
                "stock_median_ttft_ms": round(a_ttft, 3),
                "opt_median_ttft_ms": round(b_ttft, 3),
                "ttft_speedup_x": round(a_ttft / b_ttft, 3),
                "stock_median_wall_ms": round(a_wall, 3),
                "opt_median_wall_ms": round(b_wall, 3),
                "wall_speedup_x": round(a_wall / b_wall, 3),
                "stock_req_s": round(a_rps, 2),
                "opt_req_s": round(b_rps, 2),
                "throughput_speedup_x": round(b_rps / a_rps, 3),
                "stock_extra_http_per_32_reqs": int(statistics.median(x["extra_http"] for x in arm_a)),
                "opt_extra_http_per_32_reqs": int(statistics.median(x["extra_http"] for x in arm_b)),
            }
    finally:
        srv.shutdown()


def bench_mlx_32k_4_cliff(stock_mod: types.ModuleType) -> dict[str, Any]:
    lock = threading.Lock()
    state = {"active": 0, "oom": 0}

    class CliffEngine(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def do_GET(self) -> None:
            data = json.dumps({"object": "list", "data": [{"id": "Qwen4-35B-A3B-4bit"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if self.path != "/v1/chat/completions":
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            est = len(raw) // 4
            with lock:
                if state["active"] + est > 80_000 and state["active"] > 0:
                    state["oom"] += 1
                    err = b'{"error":{"message":"generation_failed: VK_ERROR_OUT_OF_DEVICE_MEMORY"}}'
                    self.send_response(500)
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return
                state["active"] += est
            try:
                time.sleep(0.08)
                sse = (
                    b'data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,'
                    b'"delta":{"content":"ok"},"finish_reason":null}]}\n\n'
                    b'data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,'
                    b'"delta":{},"finish_reason":"stop"}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(sse)))
                self.end_headers()
                self.wfile.write(sse)
            finally:
                with lock:
                    state["active"] -= est

        def log_message(self, *_: object) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), CliffEngine)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory() as td:
            route = _make_route(Path(td), f"http://127.0.0.1:{srv.server_port}")
            bodies = [
                {
                    "model": "Qwen4-35B-A3B-4bit",
                    "messages": [{"role": "user", "content": f"doc-{i} " + ("abcd " * 26_000)}],
                    "max_tokens": 16,
                }
                for i in range(4)
            ]

            def run_arm(cls: type) -> dict[str, int]:
                with lock:
                    state["active"] = 0
                    state["oom"] = 0
                sp = cls(router.load_router(route))
                ok = 0
                failed = 0

                def one(b: dict[str, Any]) -> bool:
                    out: list[str] = []
                    try:
                        sp.stream(b, out.append)
                        return bool(out and out[-1] == "data: [DONE]\n\n")
                    except Exception:
                        return False

                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    for res in ex.map(one, bodies):
                        if res:
                            ok += 1
                        else:
                            failed += 1
                return {"ok": ok, "failed": failed, "upstream_oom_hits": state["oom"]}

            return {
                "stock": run_arm(stock_mod.Splice),
                "opt": run_arm(opt_splice_server.Splice),
            }
    finally:
        srv.shutdown()


def bench_chat_stream_relay(stock_cs: types.ModuleType, rounds: int) -> dict[str, Any]:
    payload = b"".join(
        f'data: {{"id":"c1","choices":[{{"index":0,"delta":{{"content":"tok{i} "}}}}]}}\n\n'.encode()
        for i in range(256)
    ) + b"data: [DONE]\n\n"

    class _Hdr:
        def get_content_type(self) -> str:
            return "text/event-stream"

    class _Resp:
        headers = _Hdr()

        def __init__(self, raw: bytes) -> None:
            self._bio = io.BytesIO(raw)

        def readline(self, n: int = -1) -> bytes:
            return self._bio.readline(n)

    ref = b"".join(stock_cs.relay(_Resp(payload), "mlx"))
    cand = b"".join(opt_chat_stream.relay(_Resp(payload), "mlx"))
    assert ref == cand == payload, "chat_stream parity mismatch"

    def measure(mod: types.ModuleType, iters: int = 300) -> float:
        t0 = time.perf_counter()
        for _ in range(iters):
            for _chunk in mod.relay(_Resp(payload), "mlx"):
                pass
        return (time.perf_counter() - t0) * 1e3

    arm_a: list[float] = []
    arm_b: list[float] = []
    for r in range(rounds):
        order = ("A", "B") if r % 2 == 0 else ("B", "A")
        for tag in order:
            ms = measure(stock_cs if tag == "A" else opt_chat_stream)
            (arm_a if tag == "A" else arm_b).append(ms)

    a_med = statistics.median(arm_a)
    b_med = statistics.median(arm_b)
    return {
        "parity": "exact",
        "rounds": rounds,
        "stock_ms": round(a_med, 2),
        "opt_ms": round(b_med, 2),
        "speedup_x": round(a_med / b_med, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    args = ap.parse_args()

    stock_cs = _load_stock_module(
        "composer/src/hccomposer/chat_stream.py",
        "hccomposer._stock_chat_stream",
        {},
    )
    stock_sp = _load_stock_module(
        "composer/src/hccomposer/splice_server.py",
        "hccomposer._stock_splice_server",
        {},
    )
    out = {
        "mlx_4chat_passthrough": bench_mlx_4chat_passthrough(stock_sp, args.rounds),
        "mlx_32k_4_cliff": bench_mlx_32k_4_cliff(stock_sp),
        "chat_stream_sse_relay": bench_chat_stream_relay(stock_cs, args.rounds),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
