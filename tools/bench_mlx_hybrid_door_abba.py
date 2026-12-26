#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Matched ABBA Python/loopback benchmark for zero-compile hybrid MLX & door speedups.

Measures A (origin/main baseline behavior) vs B (candidate) in ABBA order across:
1. worker_mlx hybrid Qwen4-35B-A3B simulation (30 ArraysCache + 10 KVCache):
   - 32K-4 shared-prefix prefill tokens, wall time, exact greedy token parity,
     eval barrier counts, and 512-step decode retained ArraysCache snapshots.
2. Composer Router live loopback HTTP/1.1 door proxy (servers warmed outside
   timed ABBA window so timings measure request/proxy work, not server shutdown):
   - 32K-body keep-alive pooling + single JSON encode (vs urllib + double json.dumps).
   - 4K-4 concurrent SSE streaming throughput & TTFT (serial lock vs 4-way batching).
   - 32K-4 shared-prefix 80K-KV-cliff workload (serial vs warmup + token-gated batching).
   - Mixed interactive p0 behind queued 32K background work (FIFO vs p0 priority).
3. spec-fabric 30-layer hybrid ArraysCache snapshot/restore (deepcopy vs O(1) clone).

Honesty note: runs locally in Python/loopback with numpy/mock hybrid models and
loopback HTTP/1.1 servers (no MLX hardware or model weights on this Linux host).
"""

from __future__ import annotations

import copy
import json
import os
import statistics
import sys

# Avoid OpenBLAS/OMP threadpool futex contention on small (512, 64) GEMMs.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import tempfile
import threading
import time
import types
import urllib.request
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "layer-splice", ROOT / "composer" / "src", ROOT / "spec-fabric" / "src"):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

from hccomposer.router import load_router, make_server  # noqa: E402
from hccomposer.router_pool import (  # noqa: E402
    DEFAULT_HTTP_POOL,
    ChatAdmissionGate,
    UpstreamHttpPool,
    estimate_body_bytes,
)
from layersplice import mlx_hybrid_runtime as mhr  # noqa: E402
from specfabric import adapters as sf_adapters  # noqa: E402


def _abba(fn_a: Callable[[], dict[str, Any]], fn_b: Callable[[], dict[str, Any]], rounds: int = 2) -> dict[str, Any]:
    """Run matched A-B-B-A interleaved trials and return medians + last metadata."""
    a_times: list[float] = []
    b_times: list[float] = []
    meta_a: dict[str, Any] = {}
    meta_b: dict[str, Any] = {}
    for _ in range(rounds):
        for label, fn, sink in (("A", fn_a, a_times), ("B", fn_b, b_times), ("B", fn_b, b_times), ("A", fn_a, a_times)):
            t0 = time.perf_counter()
            meta = fn()
            dt_ms = (time.perf_counter() - t0) * 1e3
            sink.append(dt_ms)
            if label == "A":
                meta_a = meta
            else:
                meta_b = meta
    med_a = statistics.median(a_times)
    med_b = statistics.median(b_times)
    return {
        "a_ms": round(med_a, 2),
        "b_ms": round(med_b, 2),
        "speedup": round(med_a / med_b, 2) if med_b > 0 else float("inf"),
        "a_trials_ms": [round(x, 2) for x in a_times],
        "b_trials_ms": [round(x, 2) for x in b_times],
        "meta_a": meta_a,
        "meta_b": meta_b,
    }


# ---------------------------------------------------------------------------
# 1. worker_mlx hybrid Qwen4-35B-A3B simulation (30 ArraysCache + 10 KVCache)
# ---------------------------------------------------------------------------

class _SimArr:
    def __init__(self, data: np.ndarray):
        self.arr = np.asarray(data)

    @property
    def shape(self):
        return self.arr.shape

    def __getitem__(self, item):
        return _SimArr(self.arr[item])

    def __sub__(self, other):
        b = other.arr if isinstance(other, _SimArr) else other
        return _SimArr(self.arr - b)

    def __abs__(self):
        return _SimArr(np.abs(self.arr))

    def astype(self, dtype):
        return _SimArr(self.arr.astype(dtype))

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.arr, dtype=dtype)


class _SimMx:
    float16 = np.float16
    uint32 = np.uint32
    array = _SimArr

    def __init__(self):
        self.evals = 0

    def argmax(self, x, axis=-1):
        return _SimArr(np.argmax(np.asarray(x), axis=axis))

    def topk(self, x, k=2, axis=-1):
        return _SimArr(np.sort(np.asarray(x), axis=axis)[..., -k:])

    def eval(self, *args):
        self.evals += 1


class _SimArraysCache:
    def __init__(self):
        self.cache = [None, None]
        self.left_padding = None
        self.lengths = None

    def is_trimmable(self) -> bool:
        return False

    def __getitem__(self, i):
        return self.cache[i]

    def __setitem__(self, i, v):
        self.cache[i] = v


class _SimKVCache:
    """Pre-allocated KVCache matching mlx_lm step-allocation (avoids O(S^2) mock allocs)."""

    def __init__(self, cap: int = 33_280):
        self._kbuf = np.zeros((1, cap), dtype=np.float16)
        self._vbuf = np.zeros((1, cap), dtype=np.float16)
        self.keys = None
        self.values = None
        self.offset = 0

    def is_trimmable(self) -> bool:
        return True

    def append(self, n: int) -> None:
        self.offset += n
        self.keys = _SimArr(self._kbuf[:, : self.offset])
        self.values = _SimArr(self._vbuf[:, : self.offset])

    def trim(self, n: int) -> int:
        n = min(self.offset, n)
        self.offset -= n
        if self.offset == 0:
            self.keys = None
            self.values = None
        elif n:
            self.keys = _SimArr(self._kbuf[:, : self.offset])
            self.values = _SimArr(self._vbuf[:, : self.offset])
        return n


class _BaselineUntrimLedger:
    """Exact origin/main _UntrimLedger behavior (256-entry cap)."""

    def __init__(self, caches):
        self.caches = [c for c in caches if not c.is_trimmable()]
        self.pos = 0
        self.snaps: dict[int, list] = {}

    def note(self, s_len: int):
        if not self.caches:
            return
        self.snaps[self.pos] = [(list(c.cache), c.left_padding, c.lengths) for c in self.caches]
        self.pos += s_len
        if len(self.snaps) > 256:
            for k in sorted(self.snaps)[:-256]:
                if k != 0:
                    del self.snaps[k]

    def rollback(self, n_trim: int):
        if not self.caches:
            return
        tgt = max(0, self.pos - n_trim)
        if tgt == self.pos:
            return
        for c, s in zip(self.caches, self.snaps[tgt]):
            c.cache = list(s[0])
            c.left_padding = s[1]
            c.lengths = s[2]
        self.pos = tgt
        for k in list(self.snaps):
            if k > tgt and k != 0:
                del self.snaps[k]


def bench_worker_mlx_32k4() -> dict[str, Any]:
    rng = np.random.default_rng(42)
    shared = rng.integers(10, 4096, size=30_720, dtype=np.uint32)
    chats = [
        np.concatenate([shared, rng.integers(10, 4096, size=2_048, dtype=np.uint32)])
        for _ in range(4)
    ]
    dim = 64
    emb_table = rng.standard_normal((4096, dim), dtype=np.float32) * 0.1
    w_layer = rng.standard_normal((dim, dim), dtype=np.float32) * 0.05
    w_proj = rng.standard_normal((dim, 64), dtype=np.float32)

    def make_model_and_caches():
        caches = [_SimArraysCache() for _ in range(30)] + [_SimKVCache() for _ in range(10)]
        stats = {"prefill_tokens": 0, "peak_chunk": 0}

        def embed_tokens(ids):
            arr = np.asarray(ids, dtype=np.uint32).reshape(-1)
            return _SimArr(emb_table[arr][None, :, :])  # (1, S, dim)

        def norm(h):
            return h

        def lm_head(normed):
            x = np.asarray(normed, dtype=np.float32)
            return _SimArr(x @ w_proj)

        def fwd(h, live_caches, *, ids=None):
            x = np.asarray(h, dtype=np.float32)  # (1, S, dim)
            S = int(x.shape[1])
            stats["prefill_tokens"] += S
            stats["peak_chunk"] = max(stats["peak_chunk"], S)
            # Linear projection proportional to token count (exact across chunking).
            proj = x[0] @ w_layer
            chunk_sum = proj.sum(axis=0, dtype=np.float64)
            last_state = None
            for i, c in enumerate(live_caches):
                if isinstance(c, _SimArraysCache):
                    prev = np.asarray(c[1], dtype=np.float64) if c[1] is not None else np.zeros(dim, dtype=np.float64)
                    nxt = prev + chunk_sum * (1.0 + i * 0.01)
                    c[0] = _SimArr(proj[-1].astype(np.float32))
                    c[1] = _SimArr(nxt.astype(np.float32))
                    last_state = nxt
                else:
                    c.append(S)
            out = np.empty_like(x)
            out[0] = proj
            out[0, -1, :] = proj[-1] + last_state.astype(np.float32) * 1e-4
            return _SimArr(out), []

        model = types.SimpleNamespace(model=types.SimpleNamespace(embed_tokens=embed_tokens, norm=norm))
        return model, lm_head, fwd, caches, stats

    def run_baseline() -> dict[str, Any]:
        mx = _SimMx()
        model, lm_head, fwd, caches, stats = make_model_and_caches()
        untrim = _BaselineUntrimLedger(caches)
        outputs: list[int] = []
        decode_evals = 0
        for idx, prompt in enumerate(chats):
            if idx > 0:
                for c in caches:
                    if c.is_trimmable():
                        c.trim(0xFFFFFFFF)
                untrim.rollback(0xFFFFFFFF)
            h = model.model.embed_tokens(mx.array(prompt.reshape(1, -1)))
            untrim.note(int(h.shape[1]))
            h, _ = fwd(h, caches)
            mx.eval(h)
            normed = model.model.norm(h[:, -1:, :])
            ids = mx.argmax(lm_head(normed), axis=-1)
            mx.eval(ids)
            tok = int(np.asarray(ids).reshape(-1)[0])
            outputs.append(tok)
            before = mx.evals
            for _ in range(16):
                h = model.model.embed_tokens(mx.array(np.array([[tok]], dtype=np.uint32)))
                untrim.note(1)
                h, _ = fwd(h, caches)
                mx.eval(h)
                ids = mx.argmax(lm_head(model.model.norm(h[:, -1:, :])), axis=-1)
                mx.eval(ids)
                tok = int(np.asarray(ids).reshape(-1)[0])
            decode_evals += mx.evals - before
        snap_caches = [_SimArraysCache() for _ in range(30)]
        snap_ledger = _BaselineUntrimLedger(snap_caches)
        for s in range(512):
            snap_ledger.note(1)
            for c in snap_caches:
                c[0] = _SimArr(np.array([s], dtype=np.float32))
        return {
            "tokens_forwarded": stats["prefill_tokens"],
            "peak_chunk": stats["peak_chunk"],
            "decode_eval_barriers": decode_evals,
            "decode_512_snaps": len(snap_ledger.snaps),
            "outputs": outputs,
        }

    def run_candidate() -> dict[str, Any]:
        mx = _SimMx()
        model, lm_head, fwd, caches, stats = make_model_and_caches()
        untrim = mhr.BoundedUntrimLedger(caches, max_recent_snaps=16, max_prefix_snaps=12)
        mgr = mhr.HybridPrefixManager(enabled=True, prefill_step=512, max_prefix_snaps=12)
        RESET = 1 << 7
        outputs: list[int] = []
        decode_evals = 0
        for idx, prompt in enumerate(chats):
            if idx > 0:
                mgr.on_reset_or_commit(RESET, RESET, 0xFFFFFFFF, caches, untrim, None)
            top, _, _ = mhr.run_monolith_step(
                mx, model.model.embed_tokens, model.model.norm, lm_head, fwd,
                caches, untrim, mgr, prompt, send_logits=False,
            )
            tok = int(top.reshape(-1)[0])
            outputs.append(tok)
            before = mx.evals
            for _ in range(16):
                top, _, _ = mhr.run_monolith_step(
                    mx, model.model.embed_tokens, model.model.norm, lm_head, fwd,
                    caches, untrim, mgr, np.array([tok], dtype=np.uint32), send_logits=False,
                )
                tok = int(top.reshape(-1)[0])
            decode_evals += mx.evals - before
        snap_caches = [_SimArraysCache() for _ in range(30)]
        snap_ledger = mhr.BoundedUntrimLedger(snap_caches, max_recent_snaps=16, max_prefix_snaps=12)
        for s in range(512):
            snap_ledger.note(1)
            for c in snap_caches:
                c[0] = _SimArr(np.array([s], dtype=np.float32))
        return {
            "tokens_forwarded": stats["prefill_tokens"],
            "peak_chunk": stats["peak_chunk"],
            "decode_eval_barriers": decode_evals,
            "decode_512_snaps": len(snap_ledger.snaps),
            "prefix_hits": mgr.prefix_hits,
            "tokens_reused": mgr.prefix_tokens_reused,
            "outputs": outputs,
        }

    res = _abba(run_baseline, run_candidate, rounds=2)
    assert res["meta_a"]["outputs"] == res["meta_b"]["outputs"], (
        f"parity mismatch: {res['meta_a']['outputs']} != {res['meta_b']['outputs']}"
    )
    res["parity_exact"] = True
    return res


# ---------------------------------------------------------------------------
# 2. Composer Router loopback HTTP/1.1 door proxy benchmarks
# ---------------------------------------------------------------------------

def _sse_frame(delta: dict[str, Any], finish: str | None = None) -> bytes:
    payload = {
        "id": "chatcmpl-bench",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(payload)}\n\n".encode()


def _write_chunked(handler: BaseHTTPRequestHandler, data: bytes) -> None:
    if data:
        handler.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        handler.wfile.flush()


def _start_http(stack: ExitStack, handler_cls: type[BaseHTTPRequestHandler]) -> str:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    srv.daemon_threads = True
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    stack.callback(t.join, 2.0)
    stack.callback(srv.server_close)
    stack.callback(srv.shutdown)
    return f"http://127.0.0.1:{srv.server_address[1]}"


def _make_router_door(stack: ExitStack, tmp_dir: Path, upstream_url: str, engine_extra: dict[str, Any]) -> tuple[str, Any]:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    (tmp_dir / "plan.json").write_text(json.dumps({
        "model": {"n_layers": 40, "n_heads": 32, "n_kv_heads": 4, "head_dim": 128, "kv_bytes_per_elem": 2},
        "engines": {"apple": {"prefill_s": [0, 0.002, 0], "decode_s": [0.02, 0]}},
        "links": {},
        "modes": [{"type": "single", "engine": "apple"}],
    }), encoding="utf-8")
    (tmp_dir / "ledger").mkdir(exist_ok=True)
    spec = {"url": upstream_url, "model": "qwen4-35b-a3b", **engine_extra}
    route = tmp_dir / "route.json"
    route.write_text(json.dumps({
        "plan": "plan.json",
        "ledger": "ledger",
        "engines": {"apple": spec},
    }), encoding="utf-8")
    r = load_router(route)
    srv = make_server(r, "127.0.0.1", 0)
    srv.daemon_threads = True
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    stack.callback(t.join, 2.0)
    stack.callback(srv.server_close)
    stack.callback(srv.shutdown)
    door = f"http://127.0.0.1:{srv.server_address[1]}"
    urllib.request.urlopen(f"{door}/health", timeout=5).read()
    return door, r


def bench_door_keepalive_32k_body() -> dict[str, Any]:
    """40 sequential 32K-token (~131 KiB) POSTs: urllib + double json.dumps vs keep-alive pool."""
    body = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "token " * 21_845}],  # ~131 KiB
        "max_tokens": 8,
    }
    no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    n_reqs = 40
    accepts = {"count": 0}
    cl = threading.Lock()

    class FastServer(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            with cl:
                accepts["count"] += 1

        def log_message(self, *args):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(n)
            out = b'{"id":"ok","choices":[{"message":{"role":"assistant","content":"ok"}}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    with ExitStack() as stack:
        url = _start_http(stack, FastServer)

        def run_variant(use_pool: bool) -> dict[str, Any]:
            with cl:
                accepts["count"] = 0
            pool = UpstreamHttpPool()
            try:
                for _ in range(n_reqs):
                    if use_pool:
                        _ = estimate_body_bytes(body)
                        raw = json.dumps(body).encode()
                        with pool.request(
                            "POST",
                            f"{url}/v1/chat/completions",
                            body=raw,
                            headers={"Content-Type": "application/json"},
                            timeout_s=10.0,
                        ) as resp:
                            resp.read()
                    else:
                        _ = len(json.dumps(body).encode())
                        raw = json.dumps(body).encode()
                        req = urllib.request.Request(
                            f"{url}/v1/chat/completions",
                            data=raw,
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with no_proxy.open(req, timeout=10.0) as resp:
                            resp.read()
                return {
                    "tcp_accepts": accepts["count"],
                    "pool_hits": pool.stats()["hits"] if use_pool else 0,
                }
            finally:
                pool.close_all()

        return _abba(lambda: run_variant(False), lambda: run_variant(True), rounds=2)


def bench_door_4k4_concurrent_sse() -> dict[str, Any]:
    """4 concurrent 4K SSE streams through Router: legacy serial lock vs family='omarchy-mlx' batching."""
    lock = threading.Lock()
    st = {"active": 0, "peak": 0}

    class SseEngine(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            out = b'{"data": [{"id": "qwen4-35b-a3b"}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(n)
            with lock:
                st["active"] += 1
                st["peak"] = max(st["peak"], st["active"])
            try:
                time.sleep(0.06)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                _write_chunked(self, _sse_frame({"content": "hello"}))
                time.sleep(0.04)
                _write_chunked(self, _sse_frame({}, "stop") + b"data: [DONE]\n\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            finally:
                with lock:
                    st["active"] -= 1

    payloads = [
        json.dumps({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": f"u{i}-" + ("a" * 16_000)}],
            "stream": True,
        }).encode()
        for i in range(4)
    ]

    with ExitStack() as stack, tempfile.TemporaryDirectory() as td:
        upstream = _start_http(stack, SseEngine)
        door_serial, _ = _make_router_door(stack, Path(td) / "serial", upstream, {})
        door_batch, _ = _make_router_door(stack, Path(td) / "batch", upstream, {"family": "omarchy-mlx"})

        def run_door(door: str) -> dict[str, Any]:
            with lock:
                st["active"] = 0
                st["peak"] = 0
            ttfts: list[float] = []
            tlock = threading.Lock()
            client_pool = UpstreamHttpPool(max_idle_per_host=8)

            def fire(i: int):
                t0 = time.perf_counter()
                with client_pool.request(
                    "POST",
                    f"{door}/v1/chat/completions",
                    body=payloads[i],
                    headers={"Content-Type": "application/json"},
                    timeout_s=15.0,
                ) as resp:
                    first = resp.readline()
                    ttft = (time.perf_counter() - t0) * 1e3
                    body = first + resp.read()
                    assert resp.status == 200 and b"[DONE]" in body
                with tlock:
                    ttfts.append(ttft)

            threads = [threading.Thread(target=fire, args=(i,)) for i in range(4)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=15)
            client_pool.close_all()
            return {
                "peak_active": st["peak"],
                "median_ttft_ms": round(statistics.median(ttfts), 2),
                "p95_ttft_ms": round(max(ttfts), 2),
            }

        return _abba(lambda: run_door(door_serial), lambda: run_door(door_batch), rounds=2)


def bench_door_32k4_cliff_and_warmup() -> dict[str, Any]:
    """4 concurrent 32K shared-prefix streams against an 80K-KV-cliff engine with prefix cache."""
    shared_sys = "shared-context-" + ("S" * 120_000)
    payloads = [
        json.dumps({
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": f"question-{i}-" + ("q" * 8_000)},
            ],
            "stream": True,
        }).encode()
        for i in range(4)
    ]
    lock = threading.Lock()
    st = {"active": 0, "peak": 0, "active_tokens": 0, "warmed": False, "cold": 0, "warm": 0, "errors": 0}

    class HybridCliffEngine(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            out = b'{"data": [{"id": "qwen4-35b-a3b"}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(n)
            toks = max(1, n // 4)
            with lock:
                if st["active_tokens"] + toks > 80_000:
                    st["errors"] += 1
                    overloaded = True
                else:
                    overloaded = False
                    st["active"] += 1
                    st["active_tokens"] += toks
                    st["peak"] = max(st["peak"], st["active"])
                    is_warm = st["warmed"]
                    if is_warm:
                        st["warm"] += 1
                    else:
                        st["cold"] += 1
            if overloaded:
                self.send_response(503)
                self.send_header("Content-Length", "17")
                self.end_headers()
                self.wfile.write(b"generation_failed")
                return
            try:
                # Cold 32K prefill = 100ms, warm shared-prefix hit = 20ms, decode = 100ms.
                time.sleep(0.02 if is_warm else 0.10)
                with lock:
                    st["warmed"] = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                _write_chunked(self, _sse_frame({"content": "ok"}))
                time.sleep(0.10)
                _write_chunked(self, _sse_frame({}, "stop") + b"data: [DONE]\n\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            finally:
                with lock:
                    st["active"] -= 1
                    st["active_tokens"] -= toks

    with ExitStack() as stack, tempfile.TemporaryDirectory() as td:
        upstream = _start_http(stack, HybridCliffEngine)
        door_serial, r_serial = _make_router_door(stack, Path(td) / "serial", upstream, {})
        door_batch, r_batch = _make_router_door(
            stack,
            Path(td) / "batch",
            upstream,
            {"family": "omarchy-mlx", "max_inflight": 4, "max_inflight_tokens": 81_920, "prefix_warmup": True},
        )

        def run_door(door: str, router_obj: Any) -> dict[str, Any]:
            with lock:
                st.update(active=0, peak=0, active_tokens=0, warmed=False, cold=0, warm=0, errors=0)
            gate = router_obj._chat_gates.get("apple")
            if gate is not None:
                gate._warm_prefixes.clear()
                gate._warming_prefixes.clear()
            ttfts: list[float] = []
            tlock = threading.Lock()
            client_pool = UpstreamHttpPool(max_idle_per_host=8)

            def fire(i: int):
                t0 = time.perf_counter()
                with client_pool.request(
                    "POST",
                    f"{door}/v1/chat/completions",
                    body=payloads[i],
                    headers={"Content-Type": "application/json"},
                    timeout_s=15.0,
                ) as resp:
                    first = resp.readline()
                    ttft = (time.perf_counter() - t0) * 1e3
                    body = first + resp.read()
                    assert resp.status == 200 and b"[DONE]" in body
                with tlock:
                    ttfts.append(ttft)

            threads = [threading.Thread(target=fire, args=(i,)) for i in range(4)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=15)
            client_pool.close_all()
            return {
                "peak_active": st["peak"],
                "cold_prefills": st["cold"],
                "warm_hits": st["warm"],
                "errors": st["errors"],
                "median_ttft_ms": round(statistics.median(ttfts), 2),
                "p95_ttft_ms": round(max(ttfts), 2),
            }

        return _abba(lambda: run_door(door_serial, r_serial), lambda: run_door(door_batch, r_batch), rounds=2)


def bench_door_p0_priority_wait() -> dict[str, Any]:
    """Interactive p0 wait time behind 2 queued 32K background jobs: FIFO queue vs p0 preemption."""
    def run_variant(use_priority: bool) -> dict[str, Any]:
        gate = ChatAdmissionGate(max_inflight=1, max_inflight_tokens=40_000, prefix_warmup=False)
        holder_started = threading.Event()
        p0_wait_ms = {"val": 0.0}

        def bg(hold_s: float, first: bool = False):
            # In baseline A (no priority / no SJF), requests share equal key (same priority & tokens -> FIFO).
            with gate.admit(32_000, priority=3 if use_priority else 2):
                if first:
                    holder_started.set()
                time.sleep(hold_s)

        def interactive():
            t0 = time.perf_counter()
            toks = 512 if use_priority else 32_000
            with gate.admit(toks, priority=0 if use_priority else 2):
                p0_wait_ms["val"] = (time.perf_counter() - t0) * 1e3
                time.sleep(0.01)

        t0 = threading.Thread(target=bg, args=(0.06, True))
        t1 = threading.Thread(target=bg, args=(0.06,))
        t2 = threading.Thread(target=bg, args=(0.06,))
        tp = threading.Thread(target=interactive)
        t0.start()
        holder_started.wait(timeout=2.0)
        t1.start()
        time.sleep(0.005)
        t2.start()
        time.sleep(0.005)
        tp.start()
        for t in (t0, t1, t2, tp):
            t.join(timeout=5.0)
        return {"p0_queue_wait_ms": round(p0_wait_ms["val"], 2)}

    # Measure p0_queue_wait_ms explicitly via ABBA medians!
    a_waits: list[float] = []
    b_waits: list[float] = []
    for _ in range(2):
        for label, use_prio, sink in (("A", False, a_waits), ("B", True, b_waits), ("B", True, b_waits), ("A", False, a_waits)):
            sink.append(run_variant(use_prio)["p0_queue_wait_ms"])
    med_a = statistics.median(a_waits)
    med_b = statistics.median(b_waits)
    return {
        "a_ms": round(med_a, 2),
        "b_ms": round(med_b, 2),
        "speedup": round(med_a / med_b, 2) if med_b > 0 else float("inf"),
        "a_trials_ms": a_waits,
        "b_trials_ms": b_waits,
    }


# ---------------------------------------------------------------------------
# 3. spec-fabric 30-layer hybrid ArraysCache snapshot/restore
# ---------------------------------------------------------------------------

class _HybridArraysCache:
    def __init__(self, conv: np.ndarray, ssm: np.ndarray):
        self.cache = [conv, ssm]
        self.left_padding = None
        self.lengths = None

    def is_trimmable(self) -> bool:
        return False


def bench_specfabric_arrays_snapshot() -> dict[str, Any]:
    """40 draft+verify rollback checkpoints across 30 hybrid ArraysCache layers (~16 MiB)."""
    caches = [
        _HybridArraysCache(
            np.zeros((1, 16, 128), dtype=np.float16),
            np.zeros((1, 16, 128, 128), dtype=np.float16),
        )
        for _ in range(30)
    ]
    iters = 40

    def run_baseline() -> dict[str, Any]:
        for _ in range(iters):
            snap = [copy.deepcopy(c) for c in caches]
            _ = [copy.deepcopy(s) for s in snap]
        return {"layers": len(caches), "iters": iters}

    def run_candidate() -> dict[str, Any]:
        for _ in range(iters):
            snap = sf_adapters._snapshot_caches(caches, rows=4)
            _ = sf_adapters._restore_caches(caches, snap, over=4)
        return {"layers": len(caches), "iters": iters}

    return _abba(run_baseline, run_candidate, rounds=2)


def main() -> int:
    results = {
        "worker_mlx_32k4_shared_prefix": bench_worker_mlx_32k4(),
        "door_keepalive_32k_body": bench_door_keepalive_32k_body(),
        "door_4k4_concurrent_sse": bench_door_4k4_concurrent_sse(),
        "door_32k4_cliff_warmup": bench_door_32k4_cliff_and_warmup(),
        "door_p0_priority_wait": bench_door_p0_priority_wait(),
        "specfabric_30layer_arrays_snapshot": bench_specfabric_arrays_snapshot(),
    }
    DEFAULT_HTTP_POOL.close_all()
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
