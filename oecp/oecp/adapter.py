"""OECP-1 Level-0 discovery adapter (`oecp-adapter`).

A stdlib-only HTTP shim that fronts an OpenAI-compatible inference engine
(llama.cpp, Strata, mlx-serve, ...) and adds the OECP-1 L0 surface:

- ``GET /.well-known/oecp`` and ``GET /v1/oecp/capabilities``
- ``GET /v1/oecp/stats``

Every other request is proxied to the upstream unchanged. Any ``/v1/oecp/*``
or ``/.well-known/oecp*`` path the adapter does not implement returns a
structured ``OECP_ERR_UNSUPPORTED`` refusal (SPEC.md section 2) — the shim
never silently degrades.

The adapter implements L0 only. It does not fabricate L1/L2 capability:
``supported_levels`` is always ``[0]`` and every unimplemented feature is
advertised ``absent``.
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from . import OECP_VERSION
from .discover import build_capabilities
from .errors import (
    OECP_ERR_CAPACITY,
    OECP_ERR_INTERNAL,
    OECP_ERR_INVALID_ARG,
    OECP_ERR_UNSUPPORTED,
    OecpError,
    OecpStatus,
    error_payload,
)

DEFAULT_LISTEN = ("127.0.0.1", 8641)
DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024

# Path fragments that count as generation traffic for /v1/oecp/stats.
_GENERATION_MARKERS = ("/completion", "/chat/completions", "/v1/completions", "/v1/responses", "/generate", "/infer")


def _error_payload(code: int | OecpStatus, name: str, message: str) -> bytes:
    return error_payload(code, message, name=name)


class Stats:
    def __init__(self) -> None:
        self.started = time.time()
        self.requests_total = 0
        self.generation_requests = 0
        self.prefill_tokens_total = 0
        self.decode_tokens_total = 0
        self.errors_total = 0
        self._lock = threading.Lock()
        self._cache = {"prefix_hits": 0, "prefix_tokens_reused": 0, "state_exports": 0, "state_imports": 0}

    def observe_usage(self, payload: bytes) -> None:
        """Count reported reuse, never a prompt match or request for caching."""
        try:
            usage = json.loads(payload)["usage"]
            cached = usage["prompt_tokens_details"]["cached_tokens"]
            total = usage["prompt_tokens"]
        except (ValueError, TypeError, KeyError, RecursionError):
            return
        if type(cached) is int and type(total) is int and 0 < cached <= total:
            with self._lock:
                self._cache["prefix_hits"] += 1
                self._cache["prefix_tokens_reused"] += cached

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            cache = self._cache.copy()
        return {
            "oecp_version": OECP_VERSION,
            "mode": "shim",
            "spec_decode_active": False,
            "requests_total": self.requests_total,
            "prefill_tokens_total": self.prefill_tokens_total,
            "decode_tokens_total": self.decode_tokens_total,
            "spec": {
                "rounds": 0,
                "offered": 0,
                "accepted": 0,
                "verify_rows": 0,
                "draft_us_total": 0,
                "verify_us_total": 0,
                "commit_us_total": 0,
            },
            "cache": cache,
            "shim": {
                "uptime_s": round(time.time() - self.started, 3),
                "generation_requests": self.generation_requests,
                "upstream_errors": self.errors_total,
                "note": "L0 shim; cache counts only reported cached_tokens in non-streaming JSON usage. "
                "Prefill and decode totals stay 0.",
            },
        }


class AdapterState:
    def __init__(self, upstream: str, engine: str, gguf: str | None, declared: dict[str, Any]) -> None:
        self.upstream = upstream.rstrip("/")
        self.engine = engine
        self.gguf = gguf
        self.declared = declared
        self.stats = Stats()
        self._capabilities: dict[str, Any] | None = None

    def capabilities(self) -> dict[str, Any]:
        if self._capabilities is None:
            self._capabilities = build_capabilities(self.upstream, self.engine, self.gguf, self.declared)
        return self._capabilities


class OecpHandler(BaseHTTPRequestHandler):
    server_version = "oecp-adapter/0.1"
    protocol_version = "HTTP/1.1"

    @property
    def state(self) -> AdapterState:
        return self.server.state  # type: ignore[attr-defined]

    # -- routing ---------------------------------------------------------

    def _path(self) -> str:
        return urlsplit(self.path).path

    def _is_oecp_path(self) -> bool:
        p = self._path()
        return p == "/.well-known/oecp" or p.startswith("/.well-known/oecp/") or p.startswith("/v1/oecp")

    def _send_json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, status: int, code: int | OecpStatus, name: str, message: str) -> None:
        body = _error_payload(code, name, message)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_oecp_error(self, err: OecpError, *, http_status: int | None = None) -> None:
        status = err.http_status if http_status is None else http_status
        self._send_error(status, err.code, err.name, err.message)

    def _route(self) -> None:
        path = self._path()
        try:
            if path in ("/.well-known/oecp", "/v1/oecp/capabilities") and self.command == "GET":
                self._send_json(self.state.capabilities())
                return
            if path == "/v1/oecp/stats" and self.command == "GET":
                self._send_json(self.state.stats.snapshot())
                return
            if self._is_oecp_path():
                # L0 shim: every other OECP operation is unadvertised -> fail closed.
                raise OecpError(
                    OECP_ERR_UNSUPPORTED,
                    f"oecp-adapter implements L0 only; {self.command} {path} is not supported",
                )
            self._proxy()
        except OecpError as exc:
            self.state.stats.errors_total += 1
            self._send_oecp_error(exc)

    # -- upstream proxy ---------------------------------------------------

    def _proxy(self) -> None:
        st = self.state.stats
        st.requests_total += 1
        path = self.path
        generation = self.command == "POST" and self._path().endswith(_GENERATION_MARKERS)
        if generation:
            st.generation_requests += 1
        raw_len = self.headers.get("Content-Length")
        try:
            length = int(raw_len) if raw_len else 0
        except ValueError as exc:
            raise OecpError(OECP_ERR_INVALID_ARG, f"invalid Content-Length header: {raw_len!r}") from exc
        if length < 0:
            raise OecpError(OECP_ERR_INVALID_ARG, f"negative Content-Length: {length}")
        if length > DEFAULT_MAX_BODY_BYTES:
            raise OecpError(
                OECP_ERR_CAPACITY,
                f"request body {length} bytes exceeds limit {DEFAULT_MAX_BODY_BYTES}",
            )
        body = self.rfile.read(length) if length else None
        url = self.state.upstream + path
        headers = {"Content-Type": self.headers.get("Content-Type", "application/json")}
        auth = self.headers.get("Authorization")
        if auth:
            headers["Authorization"] = auth
        req = urllib.request.Request(url, data=body, headers=headers, method=self.command)
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                payload = resp.read()
                ctype = resp.headers.get("Content-Type", "application/json")
                if generation and resp.headers.get_content_type() == "application/json":
                    st.observe_usage(payload)
                self.send_response(resp.status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
        except urllib.error.HTTPError as exc:
            payload = exc.read()
            self.send_response(exc.code)
            self.send_header("Content-Type", exc.headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (http.client.HTTPException, OSError) as exc:
            st.errors_total += 1
            self._send_oecp_error(
                OecpError(OECP_ERR_INTERNAL, f"upstream unreachable: {exc}"),
                http_status=502,
            )

    do_GET = _route
    do_POST = _route
    do_PUT = _route
    do_DELETE = _route
    do_PATCH = _route
    do_HEAD = _route
    do_OPTIONS = _route

    def log_message(self, fmt: str, *args: Any) -> None:
        pass


def make_server(listen: tuple[str, int], state: AdapterState) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(listen, OecpHandler)
    server.state = state  # type: ignore[attr-defined]
    return server


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="oecp-adapter", description=__doc__.splitlines()[0])
    ap.add_argument("--upstream", required=True, help="upstream engine base URL, e.g. http://127.0.0.1:8080")
    ap.add_argument("--listen", default=f"{DEFAULT_LISTEN[0]}:{DEFAULT_LISTEN[1]}", help="listen address host:port")
    ap.add_argument("--engine", default="unknown", help="engine name reported in capabilities")
    ap.add_argument("--gguf", default=None, help="local GGUF path (or first shard) for vocab/arch facts")
    ap.add_argument("--vocab-size", type=int, default=None)
    ap.add_argument("--eos-ids", default=None, help="comma-separated EOS token ids")
    ap.add_argument(
        "--probe-ids", default=None, help="comma-separated OECP probe token ids (fallback when /tokenize is absent)"
    )
    ap.add_argument("--uds-bin-path", default=None, help="optional live OECP-1 uds_bin socket path to advertise")
    ap.add_argument("--cxl-shm-path", default=None, help="optional live OECP-1 cxl_shm region path to advertise")
    args = ap.parse_args(argv)

    host, _, port = args.listen.rpartition(":")
    listen = (host or DEFAULT_LISTEN[0], int(port or DEFAULT_LISTEN[1]))
    declared: dict[str, Any] = {}
    if args.vocab_size is not None:
        declared["vocab_size"] = args.vocab_size
    if args.eos_ids:
        declared["eos_token_ids"] = [int(x) for x in args.eos_ids.split(",") if x.strip()]
    if args.probe_ids:
        declared["probe_token_ids"] = [int(x) for x in args.probe_ids.split(",") if x.strip()]
    if args.uds_bin_path:
        declared["uds_bin_path"] = args.uds_bin_path
    if args.cxl_shm_path:
        declared["cxl_shm_path"] = args.cxl_shm_path

    state = AdapterState(args.upstream, args.engine, args.gguf, declared)
    server = make_server(listen, state)
    print(
        f"oecp-adapter: {args.engine} shim on http://{listen[0]}:{listen[1]} -> {args.upstream} (L0 only)", flush=True
    )
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
