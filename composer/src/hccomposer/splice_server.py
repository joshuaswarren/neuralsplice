"""Splice front door: one drop-in OpenAI-compatible HTTP port for the
whole composed fabric.

- `model` "splice"/"composer"/"auto" asks the planner (the same
  `Router.decide` the `route` service uses): short prompts land on the
  local fast path, long prompts cross over to the live xkv-bridge
  prefill->KV->decode handoff, and specfabric modes run when a spec
  executor is configured.
- A mode label as `model` forces that mode.
- single/xkv execution reuses `Router.complete` unchanged — the tested
  slot-save/restore/erase handoff, parity gating, quarantine and
  single-engine fallback all carry over.
- specfabric modes run through an injected `SpecExecutor` (Pillar 3
  seam). `HttpSpecExecutor` proxies to a spec-fabric front-door service
  over its own OpenAI wire; tests inject engines directly.

Surface:
  GET  /health                {"status": "ok"}
  GET  /v1/models             "splice" plus every mode label
  POST /v1/completions        OpenAI text completion (SSE on stream:true)
  POST /v1/chat/completions   OpenAI chat completion (SSE on stream:true)
  GET  /v1/splice/status      engine health, quarantine, mode runnability
  GET  /v1/splice/ready       200 when any mode can run, 503 otherwise
  GET  /v1/splice/plan        per-mode estimate and the AUTO pick for a
                              given prompt_tokens/max_tokens

`"parity": true` compares observed token IDs with an independent single
run of the output engine. Missing IDs or a missing single mode mean unchecked.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from .http_limits import LimitedHandler, LimitedServer
from pathlib import Path
from typing import Any, Protocol

from . import augur
from .handoff import HANDOFF_MODEL, stream_frames
from .npu_multimodal import NpuMultimodalPreSplice, PreSpliceStats
from .planner import Request, Single, XKVBridge, estimate
from .router import AUTO, RouteError, Router, load_router

SPLICE_MODEL = "splice"
AUTO_MODELS = frozenset({SPLICE_MODEL, AUTO, "auto"})
_SAMPLING_KEYS = (
    "temperature", "top_p", "top_k", "min_p", "seed", "stop",
    "presence_penalty", "frequency_penalty", "repeat_penalty", "cache_prompt",
)


@dataclass(frozen=True)
class SpecLegs:
    draft_url: str
    verify_url: str
    draft_engine: str = ""
    verify_engine: str = ""


@dataclass(frozen=True)
class SpecOutcome:
    token_ids: list[int]
    text: str
    finish: str = "stop"
    logprobs: Mapping[str, Any] | None = None


class SpecExecutor(Protocol):
    """Pillar 3 seam: runs one speculative session for a route's legs.

    `on_text` is an optional streaming callback receiving detokenized
    deltas as the session emits them."""

    def run(
        self,
        legs: SpecLegs,
        prompt: str,
        max_tokens: int,
        on_text: Callable[[str], None] | None = None,
        logprobs: bool = False,
    ) -> SpecOutcome: ...


def _upstream_status(code: Any) -> int:
    """An upstream `error.code` is an HTTP status only when it is a real
    4xx/5xx number; OpenAI-style string codes and anything else map to
    502 — the upstream failed, whatever it called the failure."""
    if isinstance(code, bool):
        return 502
    # str.isdigit() alone accepts Unicode digits ("²") that int() rejects,
    # and >4300-digit decimals hit int()'s conversion limit — only a
    # 3-digit ASCII string can be an HTTP status anyway
    if isinstance(code, int) or (
        isinstance(code, str) and len(code) == 3
        and code.isascii() and code.isdigit()
    ):
        status = int(code)
        if 400 <= status <= 599:
            return status
    return 502


def _valid_ids(value: Any) -> list[int] | None:
    """A list of ints, or None when the value is not one."""
    if not isinstance(value, list) or any(
        not isinstance(t, int) or isinstance(t, bool) for t in value
    ):
        return None
    return value


def _logprob_ids(reply: Mapping[str, Any]) -> list[int] | None:
    """Observed generated-token ids out of a `logprobs` completion reply —
    llama.cpp's OpenAI surface carries each emitted token's `id` under
    choices[0].logprobs.content. None when the reply has no such list."""
    choices = reply.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        return None
    logprobs = choices[0].get("logprobs")
    content = logprobs.get("content") if isinstance(logprobs, Mapping) else None
    if not isinstance(content, list):
        return None
    ids = [entry.get("id") if isinstance(entry, Mapping) else None for entry in content]
    return _valid_ids(ids)


class HttpSpecExecutor:
    """Spec executor over a spec-fabric front-door service's OpenAI wire.

    The upstream call streams (`"stream": true`), so text deltas reach
    `on_text` as the SF1 session emits them — and the finish reason and
    token ids are recovered from the stream's final frames."""

    def __init__(self, base_url: str, timeout: float = 600.0) -> None:
        self._base = base_url.rstrip("/")
        self._timeout = timeout

    def run(
        self,
        legs: SpecLegs,
        prompt: str,
        max_tokens: int,
        on_text: Callable[[str], None] | None = None,
        logprobs: bool = False,
    ) -> SpecOutcome:
        body = {
            "model": "specfabric",
            "prompt": prompt,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            # asks the door to carry token_ids in a meta frame
            "splice_meta": True,
            "logprobs": logprobs,
            # the front door uses per-mode legs when the plan names them
            "spec_legs": {
                "draft_url": legs.draft_url,
                "verify_url": legs.verify_url,
                "draft_engine": legs.draft_engine,
                "verify_engine": legs.verify_engine,
            },
        }
        req = urllib.request.Request(
            f"{self._base}/v1/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            resp = urllib.request.urlopen(req, timeout=self._timeout)
        except urllib.error.HTTPError as error:
            raise RouteError(502, f"spec executor: HTTP {error.code}") from None
        except OSError as error:
            raise RouteError(502, f"spec executor: {error}") from None
        try:
            return self._consume(resp, on_text)
        finally:
            resp.close()

    def _consume(
        self,
        resp: Any,
        on_text: Callable[[str], None] | None,
    ) -> SpecOutcome:
        """Parse upstream SSE frames as they arrive. Falls back to a plain
        JSON reply for doors that ignore the stream flag."""
        text_parts: list[str] = []
        token_ids: list[int] = []
        logprobs: Mapping[str, Any] | None = None
        finish = "stop"
        saw_data = False
        terminal = False
        raw: list[str] = []
        for line_bytes in resp:
            line = line_bytes.decode("utf-8", "replace").strip()
            if not line:
                continue
            raw.append(line)
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                terminal = True
                break
            saw_data = True
            try:
                frame = json.loads(payload)
            except json.JSONDecodeError:
                raise RouteError(
                    502, "spec executor: malformed SSE data frame") from None
            if not isinstance(frame, dict):
                raise RouteError(
                    502, "spec executor: malformed SSE data frame")
            error = frame.get("error")
            if error:
                if isinstance(error, dict):
                    raise RouteError(
                        _upstream_status(error.get("code")),
                        f"spec executor: {error.get('message', '')}")
                raise RouteError(502, f"spec executor: {error}")
            if frame.get("object") == "specfabric.meta":
                # `or []` would launder invalid falsy values ({}, false) —
                # only a missing key defaults
                ids = _valid_ids(frame.get("token_ids", []))
                if ids is None:
                    raise RouteError(
                        502, "spec executor: malformed specfabric.meta frame")
                token_ids = ids
                meta_lp = frame.get("logprobs")
                if isinstance(meta_lp, dict):
                    logprobs = meta_lp
                continue
            choices = frame.get("choices")
            if choices is not None and not isinstance(choices, list):
                raise RouteError(
                    502, "spec executor: malformed SSE data frame")
            for choice in choices or []:
                if not isinstance(choice, dict):
                    raise RouteError(
                        502, "spec executor: malformed SSE data frame")
                delta_field = choice.get("delta")
                delta = str(choice.get("text") or (
                    delta_field.get("content") if isinstance(delta_field, dict) else "")
                    or "")
                if delta:
                    text_parts.append(delta)
                    if on_text is not None:
                        on_text(delta)
                if choice.get("finish_reason"):
                    finish = str(choice["finish_reason"])
                    terminal = True
        if not saw_data:
            # a door that ignores the stream flag answers one JSON reply —
            # it still has to be a real completion, not any bytes
            try:
                reply = json.loads("\n".join(raw))
            except json.JSONDecodeError:
                reply = {}
            choices = reply.get("choices") if isinstance(reply, dict) else None
            if not isinstance(choices, list) or not choices:
                raise RouteError(502, "spec executor: unreadable upstream reply")
            choice = choices[0]
            if not isinstance(choice, dict):
                raise RouteError(502, "spec executor: unreadable upstream reply")
            text = str(choice.get("text", ""))
            ids = _valid_ids(reply.get("token_ids", []))
            if ids is None:
                raise RouteError(502, "spec executor: unreadable upstream reply")
            if on_text is not None and text:
                on_text(text)
            lp = choice.get("logprobs")
            return SpecOutcome(ids, text,
                               str(choice.get("finish_reason") or "stop"),
                               lp if isinstance(lp, dict) else None)
        if not terminal:
            raise RouteError(
                502, "spec executor: stream ended before a finish frame or [DONE]")
        return SpecOutcome(token_ids, "".join(text_parts), finish, logprobs)


def _post_json(url: str, body: Mapping[str, Any], timeout: float = 30.0,
               headers: Mapping[str, str] | None = None) -> dict[str, Any]:
    request_headers = {"Content-Type": "application/json"}
    if headers:
        request_headers.update(dict(headers))
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers=request_headers
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as error:
        raise RouteError(error.code, f"{url}: HTTP {error.code}") from None
    except (OSError, http.client.HTTPException) as error:
        raise RouteError(502, f"{url}: {error}") from None


_CHAT_ONLY_KEYS = ("tools", "tool_choice", "parallel_tool_calls", "response_format")
_MLX_FAMILIES = frozenset({"omarchy-mlx", "mlx-lm"})
_DEFAULT_MLX_MAX_INFLIGHT = 4
_DEFAULT_MLX_MAX_INFLIGHT_TOKENS = 81_920
_MIN_PREFIX_BYTES = 1024
_OVERLOAD_MARKERS = (
    "generation_failed",
    "vk_error_out_of_device_memory",
    "out of memory",
    "insufficient memory",
    "kv cache full",
    "server busy",
    "overloaded",
)


def _parse_priority(headers: Mapping[str, str] | None) -> tuple[int, str | None]:
    """Extract `(rank, raw_value)` from `X-Darkhorse-Priority` (0=p0 .. 3=p3)."""
    if not headers:
        return 1, None
    raw = None
    for name, value in headers.items():
        if str(name).strip().casefold() == "x-darkhorse-priority":
            text = str(value).strip()
            if text:
                raw = text
                break
    if raw is None:
        return 1, None
    low = raw.casefold()
    if low.startswith("p0") or low in ("interactive", "urgent", "high", "realtime"):
        return 0, raw
    if low.startswith("p1") or low in ("normal", "default"):
        return 1, raw
    if low.startswith("p2") or low == "low":
        return 2, raw
    if low.startswith("p3") or low in ("background", "batch", "bulk", "idle"):
        return 3, raw
    return 1, raw


def _forward_headers(headers: Mapping[str, str] | None) -> dict[str, str]:
    """Forward sticky session and Darkhorse priority headers to upstream engines."""
    out = augur.forward_session_headers(headers)
    _, prio = _parse_priority(headers)
    if prio is not None:
        out["X-Darkhorse-Priority"] = prio
    return out


def _is_overload_text(text: str) -> bool:
    low = text.casefold()
    return any(marker in low for marker in _OVERLOAD_MARKERS)


def _estimate_prompt_tokens(body: Mapping[str, Any]) -> int:
    """Fast local prompt-token estimate without a `/tokenize` HTTP round-trip."""
    ids = body.get("prompt_token_ids")
    if isinstance(ids, list) and ids:
        return len(ids)
    prompt = body.get("prompt")
    if isinstance(prompt, list) and prompt:
        return len(prompt)
    text_bytes = 0
    word_count = 0
    image_tokens = 0
    if isinstance(prompt, str):
        text_bytes += len(prompt.encode("utf-8", "ignore"))
        word_count += len(prompt.split())
    messages = body.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            content = msg.get("content")
            if isinstance(content, str):
                text_bytes += len(content.encode("utf-8", "ignore"))
                word_count += len(content.split())
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, Mapping):
                        continue
                    txt = part.get("text")
                    if isinstance(txt, str):
                        text_bytes += len(txt.encode("utf-8", "ignore"))
                        word_count += len(txt.split())
                    elif part.get("type") == "image_url":
                        image_tokens += 1024
    tools = body.get("tools")
    tools_est = len(json.dumps(tools)) // 4 if tools else 0
    return max(1, max((text_bytes + 3) // 4, word_count) + image_tokens + tools_est)


def _prefix_fingerprint(body: Mapping[str, Any]) -> str | None:
    """Stable digest of a long shared prompt prefix (>= 1024 B) for single-flight warmup."""
    messages = body.get("messages")
    if isinstance(messages, list) and len(messages) >= 2:
        prior = json.dumps(messages[:-1], separators=(",", ":"), sort_keys=True).encode("utf-8")
        if len(prior) >= _MIN_PREFIX_BYTES:
            return hashlib.blake2b(prior, digest_size=16).hexdigest()
        last = messages[-1]
        content = last.get("content") if isinstance(last, Mapping) else None
        if isinstance(content, str) and len(content) >= _MIN_PREFIX_BYTES:
            win = 2048 if len(content) >= 4096 else _MIN_PREFIX_BYTES
            return hashlib.blake2b(prior + content[:win].encode("utf-8", "ignore"), digest_size=16).hexdigest()
    elif isinstance(messages, list) and len(messages) == 1:
        content = messages[0].get("content") if isinstance(messages[0], Mapping) else None
        if isinstance(content, str) and len(content) >= _MIN_PREFIX_BYTES:
            win = 2048 if len(content) >= 4096 else _MIN_PREFIX_BYTES
            return hashlib.blake2b(content[:win].encode("utf-8", "ignore"), digest_size=16).hexdigest()
    elif isinstance(body.get("prompt"), str) and len(body["prompt"]) >= _MIN_PREFIX_BYTES:
        text = body["prompt"]
        win = 2048 if len(text) >= 4096 else _MIN_PREFIX_BYTES
        return hashlib.blake2b(text[:win].encode("utf-8", "ignore"), digest_size=16).hexdigest()
    return None


class _UpstreamPool:
    """Thread-safe HTTP/1.1 keep-alive connection pool with TCP_NODELAY."""

    def __init__(self, max_idle: int = 16, idle_ttl_s: float = 60.0) -> None:
        self._lock = threading.Lock()
        self._idle: dict[tuple[str, str, int], deque[tuple[http.client.HTTPConnection, float]]] = {}
        self._max_idle = max_idle
        self._idle_ttl_s = idle_ttl_s

    def _acquire(self, scheme: str, host: str, port: int, timeout: float) -> tuple[http.client.HTTPConnection, bool]:
        key = (scheme, host, port)
        now = time.monotonic()
        with self._lock:
            bucket = self._idle.get(key)
            while bucket:
                conn, ts = bucket.pop()
                if now - ts <= self._idle_ttl_s and conn.sock is not None:
                    conn.timeout = timeout
                    try:
                        conn.sock.settimeout(timeout)
                        return conn, True
                    except OSError:
                        pass
                try:
                    conn.close()
                except OSError:
                    pass
        cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        conn = cls(host, port, timeout=timeout)
        conn.connect()
        if conn.sock is not None:
            try:
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        return conn, False

    def _release(self, scheme: str, host: str, port: int, conn: http.client.HTTPConnection, reusable: bool) -> None:
        if not reusable or conn.sock is None:
            try:
                conn.close()
            except OSError:
                pass
            return
        key = (scheme, host, port)
        now = time.monotonic()
        with self._lock:
            bucket = self._idle.setdefault(key, deque())
            while len(bucket) >= self._max_idle:
                old, _ = bucket.popleft()
                try:
                    old.close()
                except OSError:
                    pass
            bucket.append((conn, now))

    def request(
        self,
        url: str,
        payload: bytes,
        headers: Mapping[str, str],
        timeout: float,
    ) -> tuple[http.client.HTTPResponse, Callable[[bool], None]]:
        parsed = urllib.parse.urlsplit(url)
        scheme = parsed.scheme or "http"
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if scheme == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        req_headers = dict(headers)
        req_headers.setdefault("Content-Length", str(len(payload)))
        req_headers.setdefault("Connection", "keep-alive")

        for attempt in range(2):
            try:
                conn, reused = self._acquire(scheme, host, port, timeout)
            except (OSError, http.client.HTTPException) as err:
                raise RouteError(502, f"{url}: {err}") from None
            try:
                conn.request("POST", path, body=payload, headers=req_headers)
                resp = conn.getresponse()
            except (http.client.RemoteDisconnected, http.client.BadStatusLine, ConnectionResetError, BrokenPipeError) as err:
                try:
                    conn.close()
                except OSError:
                    pass
                if reused and attempt == 0:
                    continue
                raise RouteError(502, f"{url}: {err}") from None
            except (OSError, http.client.HTTPException) as err:
                try:
                    conn.close()
                except OSError:
                    pass
                raise RouteError(502, f"{url}: {err}") from None

            released = False

            def finish(clean: bool, _conn: http.client.HTTPConnection = conn, _resp: http.client.HTTPResponse = resp) -> None:
                nonlocal released
                if released:
                    return
                released = True
                can_reuse = clean and not _resp.will_close and _resp.isclosed()
                if not can_reuse:
                    try:
                        _resp.close()
                    except OSError:
                        pass
                self._release(scheme, host, port, _conn, can_reuse)

            return resp, finish

        raise RouteError(502, f"{url}: upstream connection failed")


@dataclass
class _GateWaiter:
    priority: int
    est_tokens: int
    prefix_key: str | None
    is_retry: bool
    seq: int
    enqueued_s: float
    granted: bool = False
    active_at_dispatch: int = 1
    tokens_at_dispatch: int = 0
    is_prefix_leader: bool = False


class _PassthroughGate:
    """Per-engine priority-queue, token-budget, prefix-warmup, and AIMD gate."""

    def __init__(
        self,
        *,
        max_inflight: int = 0,
        max_inflight_tokens: int = 0,
        prefix_warmup: bool = False,
        aging_s: float = 5.0,
        prefix_ttl_s: float = 300.0,
    ) -> None:
        self.max_inflight = max_inflight
        self.max_inflight_tokens = max_inflight_tokens
        self.prefix_warmup = prefix_warmup
        self.aging_s = aging_s
        self.prefix_ttl_s = prefix_ttl_s
        self._cond = threading.Condition()
        self.active = 0
        self.active_tokens = 0
        self.adaptive_max_tokens = 0
        self._clean_streak = 0
        self._seq = 0
        self._waiters: list[_GateWaiter] = []
        self._warming: set[str] = set()
        self._warm: dict[str, float] = {}
        self.admitted_total = 0
        self.queued_total = 0
        self.retries_total = 0
        self.overload_clamps = 0

    def effective_max_tokens(self) -> int:
        if self.adaptive_max_tokens > 0:
            if self.max_inflight_tokens > 0:
                return min(self.max_inflight_tokens, self.adaptive_max_tokens)
            return self.adaptive_max_tokens
        return self.max_inflight_tokens

    def _can_admit(self, est_tokens: int, prefix_key: str | None) -> bool:
        if self.max_inflight > 0 and self.active >= self.max_inflight:
            return False
        if self.prefix_warmup and prefix_key and prefix_key in self._warming:
            return False
        cap = self.effective_max_tokens()
        if cap > 0 and self.active > 0 and self.active_tokens + est_tokens > cap:
            return False
        return True

    def _eff_key(self, w: _GateWaiter, now: float) -> tuple[int, int, int]:
        base = max(0, w.priority - (1 if w.is_retry else 0))
        waited = max(0.0, now - w.enqueued_s)
        steps = min(3, int(waited // self.aging_s)) if self.aging_s > 0 else 0
        eff_prio = max(0, base - steps)
        shift = min(10, int(waited // self.aging_s)) if self.aging_s > 0 else 0
        return eff_prio, w.est_tokens >> shift, w.seq

    def _grant(self, w: _GateWaiter, now: float) -> None:
        self.active += 1
        self.active_tokens += w.est_tokens
        self.admitted_total += 1
        if w.is_retry:
            self.retries_total += 1
        w.active_at_dispatch = self.active
        w.tokens_at_dispatch = self.active_tokens
        if self.prefix_warmup and w.prefix_key:
            warm_ts = self._warm.get(w.prefix_key)
            if (warm_ts is None or now - warm_ts > self.prefix_ttl_s) and w.prefix_key not in self._warming:
                self._warming.add(w.prefix_key)
                w.is_prefix_leader = True
        w.granted = True

    def _promote(self, now: float) -> None:
        woke = False
        cap = self.effective_max_tokens()
        while self._waiters:
            top_blocked_prio: int | None = None
            for w in self._waiters:
                blocked_prefix = self.prefix_warmup and w.prefix_key and w.prefix_key in self._warming
                if not blocked_prefix and not self._can_admit(w.est_tokens, w.prefix_key):
                    p = self._eff_key(w, now)[0]
                    if top_blocked_prio is None or p < top_blocked_prio:
                        top_blocked_prio = p
            best: _GateWaiter | None = None
            best_key: tuple[int, int, int] | None = None
            for w in self._waiters:
                if not self._can_admit(w.est_tokens, w.prefix_key):
                    continue
                key = self._eff_key(w, now)
                if top_blocked_prio is not None and key[0] > top_blocked_prio and cap > 0 and w.est_tokens > cap // 4:
                    continue
                if best is None or key < best_key:  # type: ignore[operator]
                    best = w
                    best_key = key
            if best is None:
                break
            self._waiters.remove(best)
            self._grant(best, now)
            woke = True
        if woke:
            self._cond.notify_all()

    def acquire(
        self,
        *,
        priority: int,
        est_tokens: int,
        prefix_key: str | None,
        is_retry: bool = False,
        timeout_s: float = 300.0,
    ) -> _GateWaiter:
        now = time.monotonic()
        with self._cond:
            self._seq += 1
            w = _GateWaiter(priority, est_tokens, prefix_key, is_retry, self._seq, now)
            if not self._waiters and self._can_admit(est_tokens, prefix_key):
                self._grant(w, now)
                return w
            self.queued_total += 1
            self._waiters.append(w)
            self._promote(now)
            if w.granted:
                return w
            deadline = now + timeout_s
            while not w.granted:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    if w in self._waiters:
                        self._waiters.remove(w)
                    self._promote(time.monotonic())
                    raise RouteError(503, "passthrough admission queue timeout")
                self._cond.wait(timeout=min(rem, self.aging_s))
                if not w.granted:
                    self._promote(time.monotonic())
            return w

    def is_concurrent(self, lease: _GateWaiter) -> bool:
        if lease.active_at_dispatch > 1:
            return True
        with self._cond:
            return self.active > 1

    def on_first_byte(self, lease: _GateWaiter) -> None:
        if not lease.is_prefix_leader:
            return
        with self._cond:
            if lease.is_prefix_leader and lease.prefix_key:
                lease.is_prefix_leader = False
                self._warming.discard(lease.prefix_key)
                self._warm[lease.prefix_key] = time.monotonic()
                if len(self._warm) > 64:
                    oldest = min(self._warm, key=self._warm.__getitem__)
                    del self._warm[oldest]
                self._promote(time.monotonic())

    def record_overload(self, lease: _GateWaiter) -> None:
        with self._cond:
            self._clean_streak = 0
            conc_active = max(self.active, lease.active_at_dispatch)
            if conc_active <= 1:
                return
            conc_tokens = max(self.active_tokens, lease.tokens_at_dispatch)
            safe = min(max(1, conc_tokens // 2), max(1, conc_tokens - lease.est_tokens))
            cur = self.effective_max_tokens()
            self.adaptive_max_tokens = max(1, min(cur, safe) if cur > 0 else safe)
            self.overload_clamps += 1

    def release(self, lease: _GateWaiter, *, succeeded: bool) -> None:
        with self._cond:
            now = time.monotonic()
            if lease.is_prefix_leader and lease.prefix_key:
                lease.is_prefix_leader = False
                self._warming.discard(lease.prefix_key)
                if succeeded:
                    self._warm[lease.prefix_key] = now
            self.active = max(0, self.active - 1)
            self.active_tokens = max(0, self.active_tokens - lease.est_tokens)
            if succeeded and self.adaptive_max_tokens > 0:
                self._clean_streak += 1
                if self._clean_streak >= 8:
                    self._clean_streak = 0
                    grown = self.adaptive_max_tokens + max(4096, self.adaptive_max_tokens // 8)
                    if self.max_inflight_tokens > 0 and grown >= self.max_inflight_tokens:
                        self.adaptive_max_tokens = 0
                    else:
                        self.adaptive_max_tokens = grown
            self._promote(now)


def _fast_sse_delta_frame(frame: dict[str, Any]) -> bool:
    """Only skip re-encoding when the relay would keep this choice unchanged."""
    choices = frame.get("choices")
    if "error" in frame or "usage" in frame or not isinstance(choices, list) or len(choices) != 1:
        return False
    choice = choices[0]
    return (
        isinstance(choice, dict)
        and type(choice.get("index")) is int
        and choice["index"] == 0
        and isinstance(choice.get("delta"), dict)
        and "finish_reason" in choice
        and choice["finish_reason"] is None
    )


class Splice:
    """The front door: decide -> execute -> answer in OpenAI shape."""

    def __init__(
        self,
        router: Router,
        spec: SpecExecutor | None = None,
        apply_template: Callable[[str, Sequence[Mapping[str, Any]]], str] | None = None,
        *,
        health_ttl_s: float = 2.0,
        npu_multimodal: NpuMultimodalPreSplice | None = None,
    ) -> None:
        self._router = router
        self._spec = spec
        if spec is not None:
            # an executor exists for specfabric modes: ungate them
            router._specfabric_executor = True
        self._apply_template = apply_template or self._llama_apply_template
        self._npu_multimodal = (
            npu_multimodal if npu_multimodal is not None else NpuMultimodalPreSplice.from_env()
        )
        self._presplice_local = threading.local()
        self._pool = _UpstreamPool()
        self._health_ttl_s = health_ttl_s
        self._health_lock = threading.Lock()
        self._health_cache: tuple[float, set[str]] | None = None
        self._gates_lock = threading.Lock()
        self._gates: dict[str, _PassthroughGate] = {}
        endpoints = getattr(router, "endpoints", None)
        if isinstance(endpoints, Mapping):
            for name, ep in endpoints.items():
                family = str(getattr(ep, "family", "") or "").casefold()
                if family in _MLX_FAMILIES:
                    self._gates[ep.url] = _PassthroughGate(
                        max_inflight=_DEFAULT_MLX_MAX_INFLIGHT,
                        max_inflight_tokens=_DEFAULT_MLX_MAX_INFLIGHT_TOKENS,
                        prefix_warmup=True,
                    )

    # ---- engine helpers -----------------------------------------------------

    def _llama_apply_template(self, url: str, messages: Sequence[Mapping[str, Any]]) -> str:
        prompt = _post_json(f"{url}/apply-template", {"messages": list(messages)}).get("prompt")
        if not isinstance(prompt, str):
            raise RouteError(502, "apply-template returned no prompt")
        return prompt

    def _healthy(self) -> set[str]:
        fresh = self._router._healthy_engines()
        with self._health_lock:
            self._health_cache = (time.monotonic(), set(fresh))
        return fresh

    def _healthy_cached(self) -> set[str]:
        now = time.monotonic()
        with self._health_lock:
            cached = self._health_cache
            if cached is not None and now - cached[0] <= self._health_ttl_s:
                return set(cached[1])
        return self._healthy()

    def _invalidate_health(self) -> None:
        with self._health_lock:
            self._health_cache = None

    def _gate_for(self, engine_url: str) -> _PassthroughGate:
        with self._gates_lock:
            gate = self._gates.get(engine_url)
            if gate is None:
                gate = _PassthroughGate()
                self._gates[engine_url] = gate
            return gate

    # ---- request handling ----------------------------------------------------

    def _prompt_text(self, body: Mapping[str, Any]) -> str:
        if isinstance(body.get("prompt"), str):
            return body["prompt"]
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise RouteError(400, "request needs a 'prompt' string or a non-empty 'messages' list")
        for name in self._healthy():
            url = self._router.endpoints[name].url
            if not url.startswith(("http://", "https://")):
                continue  # in-process engines have no HTTP surface to template with
            try:
                return self._apply_template(url, messages)
            except (RouteError, OSError):
                continue
        parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages]
        return "\n".join(parts) + "\nassistant:"

    def _decide(self, prompt: str | list[int], max_tokens: int, model: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "prompt": prompt, "max_tokens": max_tokens, "decide_only": True,
            "model": model if model not in AUTO_MODELS else AUTO,
        }
        return self._router.complete(body)

    def validate(self, body: Mapping[str, Any]) -> None:
        """Reject malformed requests before generation or response headers."""
        max_tokens = body.get("max_tokens", 16)
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
            raise RouteError(400, "max_tokens must be a positive integer")
        model = body.get("model", SPLICE_MODEL)
        if not isinstance(model, str):
            raise RouteError(400, "model must be a string")
        for bad in ("logprobs", "top_logprobs", "n"):
            if bad in body and body[bad] not in (None, 1, False):
                raise RouteError(400, f"{bad} is not supported by the splice front door")
        if body.get("stream_options") is not None and not isinstance(body["stream_options"], Mapping):
            raise RouteError(400, "stream_options must be an object")
        if "prompt" not in body and not (
            isinstance(body.get("messages"), list) and body["messages"]
        ):
            raise RouteError(
                400, "request needs a 'prompt' string or a non-empty 'messages' list")

    def _native_chat(self, body: Mapping[str, Any]) -> bool:
        # Native chat owns tool and reasoning fields. Explicit split modes use their own executor.
        if "messages" not in body:
            return False
        if any(k in body for k in _CHAT_ONLY_KEYS) or any(
            m.get("role") == "tool" or "tool_calls" in m or "reasoning_content" in m
            for m in body["messages"]
        ):
            return True
        model = body.get("model", SPLICE_MODEL)
        return not body.get("parity") and (model not in self._router.modes or model.startswith("single:"))

    def _direct_pinned_engine(self, body: Mapping[str, Any]) -> tuple[str, str, dict[str, Any]] | None:
        """Fast path for model-pinned or `single:<name>` chat passthrough.

        Skips the `/apply-template` and `/tokenize` HTTP round-trips (which
        404 on stock MLX-LM) and reuses the short-TTL health cache when the
        caller already named a single HTTP engine.
        """
        requested = str(body.get("model", SPLICE_MODEL))
        if requested in AUTO_MODELS:
            return None
        endpoints = getattr(self._router, "endpoints", None)
        if not isinstance(endpoints, Mapping) or not endpoints:
            return None
        modes = getattr(self._router, "modes", {}) or {}
        if requested in modes and not requested.startswith("single:"):
            return None
        quarantined = getattr(self._router, "_quarantined", set()) or set()

        target_name: str | None = None
        if requested.startswith("single:"):
            cand = requested.split(":", 1)[1]
            if cand in endpoints:
                target_name = cand
        else:
            for name, ep in endpoints.items():
                if ep.xkv or not ep.url.startswith(("http://", "https://")):
                    continue
                if requested == ep.model or requested in getattr(ep, "aliases", ()):
                    target_name = name
                    break
        if target_name is None:
            return None
        ep = endpoints[target_name]
        if ep.xkv or not ep.url.startswith(("http://", "https://")) or target_name in quarantined:
            return None
        healthy = self._healthy_cached()
        if target_name not in healthy:
            healthy = self._healthy()
            if target_name not in healthy:
                return None
        return ep.url, ep.model, {
            "mode": f"single:{target_name}",
            "forced": True,
            "prompt_tokens": _estimate_prompt_tokens(body),
        }

    def _passthrough_engine(
        self, body: Mapping[str, Any]
    ) -> tuple[str, str, dict[str, Any]]:
        """The HTTP engine whose native chat endpoint serves a tool/format-
        bearing request and its model id (the decided single engine when it
        is HTTP and the planner picked one, else the first healthy HTTP
        engine) plus the routing decision."""
        pinned = self._direct_pinned_engine(body)
        if pinned is not None:
            return pinned
        prompt = self._prompt_text(body)
        decision = self._decide(prompt, int(body.get("max_tokens", 16)),
                                str(body.get("model", SPLICE_MODEL)))
        mode = str(decision.get("mode", ""))
        if mode.startswith("single:"):
            name = mode.split(":", 1)[1]
            endpoint = self._router.endpoints.get(name)
            if endpoint is not None and endpoint.url.startswith(("http://", "https://")):
                return endpoint.url, endpoint.model, decision
        requested = body.get("model", SPLICE_MODEL)
        for name in sorted(self._healthy()):
            endpoint = self._router.endpoints[name]
            if requested not in AUTO_MODELS and requested not in self._router.modes \
                    and requested != endpoint.model and requested not in endpoint.aliases:
                continue
            if not endpoint.xkv and endpoint.url.startswith(("http://", "https://")):
                return endpoint.url, endpoint.model, decision
        raise RouteError(503, "no HTTP engine can serve a chat passthrough request")

    def _chat_passthrough(self, body: Mapping[str, Any],
                          headers: Mapping[str, str] | None = None) -> dict[str, Any]:
        """Tool/format-bearing chat requests take the engine's native chat
        endpoint: the flatten path drops the tool protocol (tools never
        reach apply-template, the reply carries no tool_calls) and any
        response_format grammar. The splice routing decision still picks
        the engine; the wire protocol is the backend's own."""
        model = str(body.get("model", SPLICE_MODEL))
        engine, wire_model, decision = self._passthrough_engine(body)
        forward = dict(body)
        if wire_model:
            forward["model"] = wire_model
        forward["stream"] = False
        if isinstance(body.get("stream_options"), Mapping) and \
                body["stream_options"].get("include_usage"):
            forward["stream_options"] = {"include_usage": True}
        else:
            forward.pop("stream_options", None)
        payload = json.dumps(forward).encode()
        req_headers = {"Content-Type": "application/json"}
        req_headers.update(_forward_headers(headers))
        prio_rank, _ = _parse_priority(headers)
        est_tokens = int(decision.get("prompt_tokens") or 0) or _estimate_prompt_tokens(body)
        prefix_key = _prefix_fingerprint(body)
        gate = self._gate_for(engine)
        url = f"{engine}/v1/chat/completions"

        reply: dict[str, Any] | None = None
        for attempt in range(3):
            lease = gate.acquire(
                priority=prio_rank,
                est_tokens=est_tokens,
                prefix_key=prefix_key,
                is_retry=attempt > 0,
            )
            succeeded = False
            try:
                try:
                    resp, finish = self._pool.request(url, payload, req_headers, timeout=600.0)
                except RouteError:
                    self._invalidate_health()
                    raise
                clean = False
                try:
                    raw = resp.read()
                    status = resp.status
                    clean = True
                except (OSError, http.client.HTTPException) as error:
                    raise RouteError(502, f"{url}: {error}") from None
                finally:
                    finish(clean)
                if status >= 400:
                    text = raw.decode("utf-8", "replace")
                    if attempt < 2 and gate.is_concurrent(lease) and (status == 503 or _is_overload_text(text)):
                        gate.record_overload(lease)
                        continue
                    raise RouteError(status, f"{url}: HTTP {status}")
                gate.on_first_byte(lease)
                try:
                    reply = json.loads(raw)
                except ValueError as error:
                    raise RouteError(502, f"{url}: {error}") from None
                succeeded = True
                break
            finally:
                gate.release(lease, succeeded=succeeded)

        if not isinstance(reply, dict) or not isinstance(reply.get("choices"), list) or not reply["choices"]:
            raise RouteError(502, "chat passthrough: engine returned no choices")
        resp_obj = {
            "id": reply.get("id") or f"chatcmpl-{int(time.time() * 1000):x}",
            "object": "chat.completion",
            "created": reply.get("created") or int(time.time()),
            "model": model,
            "choices": reply["choices"],
        }
        usage = reply.get("usage")
        if isinstance(usage, Mapping):
            resp_obj["usage"] = dict(usage)
        resp_obj["splice"] = {"mode": f"chat:{engine}", "decision": decision}
        return resp_obj

    def _chat_passthrough_stream(
        self, body: Mapping[str, Any], send: Callable[[str], None],
        headers: Mapping[str, str] | None = None,
    ) -> None:
        """Relay the engine's native chat SSE frames: deltas stream as they
        arrive, tool_call deltas pass through unmodified, and SSE comment
        heartbeats such as ': keep-alive' pass through instead of being
        dropped as malformed input."""
        engine, wire_model, decision = self._passthrough_engine(body)
        model = str(body.get("model", SPLICE_MODEL))
        created = int(time.time())
        cid = f"chatcmpl-{created:x}"
        forward = dict(body)
        forward["stream"] = True
        if wire_model:
            forward["model"] = wire_model
        forward.setdefault("stream_options", {"include_usage": True})
        payload = json.dumps(forward).encode()
        request_headers = {"Content-Type": "application/json"}
        request_headers.update(_forward_headers(headers))
        prio_rank, _ = _parse_priority(headers)
        est_tokens = int(decision.get("prompt_tokens") or 0) or _estimate_prompt_tokens(body)
        prefix_key = _prefix_fingerprint(body)
        gate = self._gate_for(engine)
        url = f"{engine}/v1/chat/completions"
        same_model = (not wire_model) or (model == wire_model)

        for attempt in range(3):
            lease = gate.acquire(
                priority=prio_rank,
                est_tokens=est_tokens,
                prefix_key=prefix_key,
                is_retry=attempt > 0,
            )
            succeeded = False
            try:
                try:
                    resp, finish = self._pool.request(url, payload, request_headers, timeout=600.0)
                except RouteError:
                    self._invalidate_health()
                    raise
                clean = False
                retry_overload = False
                emitted_any = False
                try:
                    if resp.status >= 400:
                        err_raw = resp.read()
                        clean = True
                        err_text = err_raw.decode("utf-8", "replace")
                        if attempt < 2 and gate.is_concurrent(lease) and (resp.status == 503 or _is_overload_text(err_text)):
                            gate.record_overload(lease)
                            retry_overload = True
                        else:
                            raise RouteError(resp.status, f"{engine}: HTTP {resp.status}")
                    else:
                        usage = None
                        finish_sent = False
                        first_data_seen = False
                        for raw in resp:
                            if augur.is_sse_comment(raw):
                                send(augur.sse_comment_frame(raw))
                                emitted_any = True
                                continue
                            if not raw.startswith(b"data:"):
                                continue
                            data_bytes = raw[5:].strip()
                            if data_bytes == b"[DONE]":
                                if not resp.will_close and resp.length is not None and 0 < resp.length <= 4:
                                    resp.read(resp.length)
                                break
                            if not first_data_seen:
                                first_data_seen = True
                                if (not emitted_any and attempt < 2 and gate.is_concurrent(lease)
                                        and _is_overload_text(data_bytes.decode("utf-8", "replace"))):
                                    gate.record_overload(lease)
                                    retry_overload = True
                                    break
                                gate.on_first_byte(lease)
                            try:
                                data = data_bytes.decode("utf-8")
                                frame = json.loads(data)
                            except ValueError as error:
                                raise RouteError(502, "malformed upstream SSE") from error
                            if not isinstance(frame, dict):
                                raise RouteError(502, "malformed upstream SSE")
                            if same_model and _fast_sse_delta_frame(frame):
                                send("data: " + data + "\n\n")
                                emitted_any = True
                                continue
                            if frame.get("error"):
                                raise RouteError(502, str(frame["error"]))
                            if frame.get("usage"):
                                usage = frame["usage"]
                            choices = frame.get("choices") or []
                            if not choices:
                                continue
                            choice = dict(choices[0])
                            choice["index"] = 0
                            finish_sent = finish_sent or bool(choice.get("finish_reason"))
                            send("data: " + json.dumps({
                                "id": cid, "object": "chat.completion.chunk",
                                "created": created, "model": model,
                                "choices": [choice],
                            }) + "\n\n")
                            emitted_any = True
                        if not retry_overload:
                            if not finish_sent:
                                raise RouteError(502, "chat stream ended without a finish reason")
                            if usage is not None:
                                send("data: " + json.dumps({
                                    "id": cid, "object": "chat.completion.chunk",
                                    "created": created, "model": model,
                                    "choices": [], "usage": usage,
                                }) + "\n\n")
                            send("data: [DONE]\n\n")
                            clean = resp.isclosed()
                            succeeded = True
                finally:
                    finish(clean)
                if retry_overload:
                    continue
                return
            finally:
                gate.release(lease, succeeded=succeeded)

        raise RouteError(503, f"{engine}: overloaded after retries")

    def _presplice_body(self, body: Mapping[str, Any]) -> tuple[Mapping[str, Any], PreSpliceStats]:
        if "messages" not in body:
            return body, PreSpliceStats()
        try:
            return self._npu_multimodal.presplice(body)
        except ValueError as error:
            raise RouteError(400, f"npu multimodal pre-splice: {error}") from None

    def complete(
        self,
        body: Mapping[str, Any],
        on_text: Callable[[str], None] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        self.validate(body)
        if getattr(self._presplice_local, "active", False):
            presplice_stats = PreSpliceStats()
        else:
            body, presplice_stats = self._presplice_body(body)
        max_tokens = int(body.get("max_tokens", 16))
        model = str(body.get("model", SPLICE_MODEL))
        if model == HANDOFF_MODEL and self._router.uses_handoff(model):
            answer = self._router.complete_handoff(body)
            if on_text is not None:
                on_text(answer["choices"][0]["message"]["content"])
            return answer
        if self._native_chat(body):
            resp = self._chat_passthrough(body, headers=headers)
            if not presplice_stats.bypassed and isinstance(resp.get("splice"), dict):
                resp["splice"]["npu_presplice"] = presplice_stats.to_dict()
            return resp
        # A token-id array is the root-lease path: ids are exact already and
        # forward verbatim (never detok/retok a cache boundary), along with
        # the session contract - session, root_prefix, cache_prompt,
        # return_tokens (agent denominator).
        prompt_ids = body["prompt"] if isinstance(body.get("prompt"), list) else None
        prompt = prompt_ids if prompt_ids is not None else self._prompt_text(body)
        decision = self._decide(prompt, max_tokens, model)
        label = decision["mode"]
        if label.startswith("specfabric:"):
            if prompt_ids is not None:
                raise RouteError(400, "token-id prompts need a stateful engine; specfabric holds no session root")
            if self._spec is None:
                raise RouteError(503, f"{label}: no spec executor is configured")
            spec = decision["specfabric"]
            # spec_legs' engine fields select adapter kinds on the fabric
            # door ("", "mlx", "llamacpp" in-process); composer endpoints
            # are plain HTTP engines, so both stay "".
            legs = SpecLegs(spec["draft"]["url"], spec["target"]["url"])
            want_logprobs = bool(body.get("logprobs"))
            emitted = False

            def emit(text: str) -> None:
                nonlocal emitted
                emitted = True
                if on_text:
                    on_text(text)

            try:
                outcome = self._spec.run(legs, prompt, max_tokens, emit if on_text else None,
                                         logprobs=want_logprobs)
            except (RouteError, OSError, ValueError) as error:
                if emitted or decision["forced"] or getattr(error, "status", 502) < 500:
                    raise
                from hccomposer.planner import Request
                single = self._router._best_single(Request(decision["prompt_tokens"], max_tokens),
                                                   AUTO if model in AUTO_MODELS else model, label)
                prev_active = getattr(self._presplice_local, "active", False)
                self._presplice_local.active = True
                try:
                    result = self.complete({**body, "model": single}, on_text,
                                           headers=headers)
                finally:
                    self._presplice_local.active = prev_active
                result["model"] = model
                result["splice"]["fallback"] = {"from": label, "error": str(error)}
                if not presplice_stats.bypassed and isinstance(result.get("splice"), dict):
                    result["splice"].setdefault("npu_presplice", presplice_stats.to_dict())
                return result
            usage: dict[str, int] = {"prompt_tokens": int(decision["prompt_tokens"])}
            if outcome.token_ids:
                # token_ids already carries the verified terminal id (native
                # return_tokens convention), so completion_tokens counts it.
                usage["completion_tokens"] = len(outcome.token_ids)
                usage["total_tokens"] = usage["prompt_tokens"] + len(outcome.token_ids)
            resp = self._shape(body, outcome.text, outcome.finish, model,
                               token_ids=outcome.token_ids, usage=usage)
            if want_logprobs and outcome.logprobs:
                resp["choices"][0]["logprobs"] = outcome.logprobs
            resp["splice"] = {"mode": label, "decision": decision}
            if not presplice_stats.bypassed:
                resp["splice"]["npu_presplice"] = presplice_stats.to_dict()
            if body.get("parity"):
                resp["splice"]["parity"] = self._parity(
                    spec["target"]["engine"], {"prompt": prompt, "max_tokens": max_tokens}, outcome.token_ids)
            return resp

        forward: dict[str, Any] = {
            "prompt": prompt, "max_tokens": max_tokens,
            "model": model if model not in AUTO_MODELS else AUTO,
        }
        for key in _SAMPLING_KEYS:
            if key in body:
                forward[key] = body[key]
        for key in ("session", "root_prefix", "group_id", "return_tokens"):
            if key in body:
                forward[key] = body[key]
        reply = self._with_ids(forward) if body.get("parity") else self._router.complete(forward)
        choices = reply.get("choices")
        choice = choices[0] if (isinstance(choices, list) and choices
                                and isinstance(choices[0], dict)) else {}
        text = str(choice.get("text") or reply.get("content") or "")
        finish = str(choice.get("finish_reason", "stop"))
        if on_text is not None and text:
            on_text(text)
        usage = {
            "prompt_tokens": int(reply.get("tokens_evaluated",
                             reply.get("usage", {}).get("prompt_tokens", 0))),
            "completion_tokens": int(reply.get("tokens_predicted",
                                 reply.get("usage", {}).get("completion_tokens", 0))),
        }
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        ids = self._ids(reply)
        resp = self._shape(body, text, finish, model, token_ids=ids, usage=usage)
        used = reply.get("model", label)
        # `used` is the reply's model field: a mode label on the single
        # path, but an engine model name on the xkv handoff paths — the
        # mode actually run is the decided label.
        mode_label = used if used in self._router.modes else label
        splice = {"mode": mode_label, "composer": reply.get("composer", {})}
        if used != mode_label:
            splice["engine"] = used
        if not presplice_stats.bypassed:
            splice["npu_presplice"] = presplice_stats.to_dict()
        resp["splice"] = splice
        if isinstance(reply.get("timings"), Mapping):
            resp["timings"] = dict(reply["timings"])
        if body.get("parity"):
            mode_entry = self._router.modes.get(mode_label)
            mode = mode_entry[0] if mode_entry is not None else None
            if isinstance(mode, (Single, XKVBridge)):
                target = mode.engine if isinstance(mode, Single) else mode.decode
                resp["splice"]["parity"] = self._parity(target.name, forward, ids)
            else:
                resp["splice"]["parity"] = {
                    "checked": False,
                    "reason": f"reply model {used!r} names no single/xkv mode"}
        return resp

    def _with_ids(self, body: Mapping[str, Any]) -> dict[str, Any]:
        try:
            return self._router.complete({**body, "logprobs": 2})
        except RouteError as error:
            if error.status not in (400, 502):
                raise
            return self._router.complete(body)

    @staticmethod
    def _ids(reply: Mapping[str, Any]) -> list[int] | None:
        # Never retokenize rendered text as proof of what the engine generated.
        if "xkv" in reply:
            return _valid_ids(reply.get("tokens"))
        choices = reply.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict) and "token_ids" in choices[0]:
            return _valid_ids(choices[0]["token_ids"])
        return _valid_ids(reply.get("token_ids")) or _logprob_ids(reply)

    def _parity(
        self, verify_engine: str, request: Mapping[str, Any], observed: Sequence[int] | None
    ) -> dict[str, Any]:
        """Compare against an independent run of the output engine alone."""
        single_label = f"single:{verify_engine}"
        if single_label not in self._router.modes:
            return {"checked": False, "reason": f"no single mode for {verify_engine}"}
        if not observed:
            return {"checked": False, "baseline": single_label, "reason": "executor returned no token ids"}
        reply = self._with_ids({**request, "model": single_label})
        base_ids = self._ids(reply)
        if not base_ids:
            return {"checked": False, "baseline": single_label,
                    "reason": "the baseline exposes no token ids"}
        return {"checked": True, "baseline": single_label,
                "match": base_ids == list(observed), "tokens": len(observed)}

    def _shape(
        self,
        body: Mapping[str, Any],
        text: str,
        finish: str,
        model: str,
        token_ids: Sequence[int] | None = None,
        usage: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        chat = "messages" in body
        choice: dict[str, Any] = {"index": 0, "finish_reason": finish}
        if chat:
            choice["message"] = {"role": "assistant", "content": text}
            obj, ident = "chat.completion", "chatcmpl"
        else:
            choice["text"] = text
            obj, ident = "text_completion", "cmpl"
        resp: dict[str, Any] = {
            "id": f"{ident}-{int(time.time() * 1000):x}",
            "object": obj,
            "created": int(time.time()),
            "model": model,
            "choices": [choice],
        }
        if usage is not None:
            resp["usage"] = dict(usage)
        if token_ids is not None:
            resp["token_ids"] = list(token_ids)
        return resp

    def stream(self, body: Mapping[str, Any], send: Callable[[str], None],
               headers: Mapping[str, str] | None = None) -> None:
        """Streaming request: each SSE frame goes through `send` the moment
        its delta is produced (spec emits per-session deltas; buffered
        upstreams emit a single content frame)."""
        parts: list[str] = []
        chat = "messages" in body
        if body.get("model") == HANDOFF_MODEL and self._router.uses_handoff(HANDOFF_MODEL):
            for chunk in stream_frames(self.complete(body, headers=headers)):
                send(chunk)
            return
        if self._native_chat(body):
            body, _ = self._presplice_body(body)
            self._chat_passthrough_stream(body, send, headers=headers)
            return
        obj = "chat.completion.chunk" if chat else "text_completion"
        model = str(body.get("model", SPLICE_MODEL))
        created = int(time.time())
        cid = f"chatcmpl-{created:x}"

        def frame(delta: str | None, finish: str | None = None) -> str:
            choice: dict[str, Any] = {"index": 0, "finish_reason": finish}
            if chat:
                choice["delta"] = {} if delta is None else {"content": delta}
            else:
                choice["text"] = delta or ""
            return "data: " + json.dumps({
                "id": cid, "object": obj,
                "created": created, "model": model,
                "choices": [choice],
            }) + "\n\n"

        def emit(text: str) -> None:
            parts.append(text)
            send(frame(text))

        resp = self.complete(body, on_text=emit, headers=headers)
        choice = resp["choices"][0]
        text = choice.get("text") or (choice.get("message") or {}).get("content") or ""
        emitted = "".join(parts)
        # send only the tail the executor never emitted — a withheld
        # suffix (e.g. an unfinished stop flush) is still the reply's text
        if text.startswith(emitted):
            tail = text[len(emitted):]
        else:
            tail = text if not emitted else ""
        if tail:
            send(frame(tail))
        send(frame(None, resp["choices"][0]["finish_reason"]))
        opts = body.get("stream_options")
        if isinstance(opts, Mapping) and opts.get("include_usage") and resp.get("usage") is not None:
            send("data: " + json.dumps({
                "id": cid, "object": obj, "created": created, "model": model,
                "choices": [], "usage": resp["usage"],
            }) + "\n\n")
        send("data: [DONE]\n\n")

    # ---- introspection -----------------------------------------------------

    def ready(self) -> tuple[bool, dict[str, Any]]:
        """Readiness for the standing service: true when at least one mode
        can actually run a request right now. A door with zero runnable
        modes answers 503 — that is what the healthcheck unit watches."""
        status = self.status()
        runnable = [m["mode"] for m in status["modes"] if m["runnable"]]
        return bool(runnable), {
            "ready": bool(runnable),
            "runnable": runnable,
            "engines_healthy": sum(1 for e in status["engines"].values() if e["healthy"]),
        }

    def status(self) -> dict[str, Any]:
        healthy = self._healthy()
        engines = {
            name: {
                "url": ep.url, "roles": sorted(ep.roles),
                "healthy": name in healthy,
                "quarantined": name in self._router._quarantined,
                **({"family": ep.family} if ep.family else {}),
                **({"capabilities": dict(ep.capabilities)} if ep.capabilities else {}),
            }
            for name, ep in self._router.endpoints.items()
        }
        modes = []
        for label, (mode, fingerprint) in self._router.modes.items():
            gap = (
                self._router._engine_gap(mode, healthy)
                or self._router._role_gap(mode)
                or self._router._executor_gap(mode)
            )
            modes.append({"mode": label, "runnable": gap is None,
                          **({"reason": gap} if gap else {})})
        return {
            "engines": engines, "modes": modes,
            "spec_executor": self._spec is not None,
            "parity_receipts": sorted(self._router.ledger.active_fingerprints()),
        }

    def plan(self, prompt_tokens: int, max_tokens: int) -> dict[str, Any]:
        healthy = self._healthy()
        request = Request(prompt_tokens, max_tokens)
        modes = []
        for label, (mode, _) in self._router.modes.items():
            gap = (
                self._router._engine_gap(mode, healthy)
                or self._router._role_gap(mode)
                or self._router._executor_gap(mode)
            )
            est = estimate(mode, request)
            modes.append({
                "mode": label, "runnable": gap is None,
                "estimate_s": {"ttft": est.ttft_s, "total": est.total_s},
                **({"reason": gap} if gap else {}),
            })
        try:
            decision = self._router.decide(prompt_tokens, max_tokens, AUTO, healthy)
            chosen = decision.mode
        except RouteError:
            chosen = None
        return {"prompt_tokens": prompt_tokens, "max_tokens": max_tokens,
                "chosen": chosen, "modes": modes}


def load_splice(
    path: Path, spec_url: str | None = None, spec: SpecExecutor | None = None
) -> Splice:
    """Route file + optional spec executor. `specfabric_executor` in the
    route file, or a configured spec service, ungates SpecFabric modes.
    A `"spec_url"` rendered into the route file wires the same executor —
    that is how a service-managed door (fixed unit ExecStart) reaches it;
    the flag wins when both are given."""
    router = load_router(path)
    if spec is None:
        if spec_url is None:
            spec_url = json.loads(path.read_text(encoding="utf-8")).get("spec_url") or None
        if spec_url:
            spec = HttpSpecExecutor(spec_url)
    return Splice(router, spec=spec)
