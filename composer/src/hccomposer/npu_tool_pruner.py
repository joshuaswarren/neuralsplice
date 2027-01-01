"""Invention #10: Hailo-10H NPU Agentic Tool-Set Pruner / MCP Tool Selector.

Prunes large OpenAI ``body["tools"]`` arrays (e.g. 20-120 MCP/agent tool schemas
consuming 4,000-15,000 prompt tokens per turn) down to the relevant subset using
the Hailo-10H Hub ``POST /v1/rerank`` endpoint (``tinyclip-rerank`` /
``rerank_fusion.hef``, which caches document embeddings in a 2048-entry SHA-256
LRU so repeat turns only embed the user query).

Zero-drop safety invariants:
- Bypasses cleanly when ``tools`` is missing/small (``<= min_tools``),
  ``tool_choice`` is ``"none"`` or forces a specific tool/function, or no user
  query can be extracted.
- Always pins tools referenced in conversation history (``tool_calls``, legacy
  ``function_call``, ``role="tool"`` / ``role="function"``), tools listed in
  ``always_keep_names``, tools explicitly named in the latest user message, and
  all non-function tool entries.
- Keeps all pinned tools plus ``max(top_k - len(pinned), 0)`` top-scoring
  unpinned tools — and when ``len(pinned) >= top_k``, still admits up to
  ``min(2, len(unpinned))`` top-scoring fresh tools so multi-step agent loops
  can always transition to a new tool.
- Preserves the exact original ordering of ``body["tools"]``, holds a
  prefix-stable per-session working set across same-domain turns (refreshing
  immediately whenever a pinned tool or top-ranked unpinned tool falls outside
  the cached set), never mutates the caller's ``body`` or ``tools`` list
  in-place, and fails open on any Hub error or malformed response.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_HUB_URL = "http://127.0.0.1:8895"
DEFAULT_TOP_K = 8
DEFAULT_MIN_TOOLS = 12
DEFAULT_MODEL = "hailo-rerank"
DEFAULT_TIMEOUT_S = 1.5
DEFAULT_MIN_FRESH_WHEN_FULL = 2
DEFAULT_STICKY = True
DEFAULT_STICKY_MAX_SESSIONS = 256
DEFAULT_STICKY_TTL_S = 900.0
DEFAULT_STICKY_TOP_CHECK = 1
_MAX_DOC_CHARS = 280
_MAX_PARAM_NAMES = 8
_MAX_QUERY_CHARS = 512
_MAX_HTTP_BYTES = 16 * 1024 * 1024
_MIN_MENTION_NAME_LEN = 3

_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
_FALSY_ENV = frozenset({"0", "false", "no", "off"})


def _env_truthy(env: Mapping[str, str], key: str) -> bool:
    return str(env.get(key, "") or "").strip().lower() in _TRUTHY_ENV


def _env_bool(env: Mapping[str, str], key: str, default: bool) -> bool:
    raw = str(env.get(key, "") or "").strip().lower()
    if not raw:
        return default
    if raw in _TRUTHY_ENV:
        return True
    if raw in _FALSY_ENV:
        return False
    raise ValueError(f"{key} must be a boolean (1/0/true/false/yes/no/on/off), got {raw!r}")


def _env_int(env: Mapping[str, str], key: str, default: int, *, min_val: int) -> int:
    raw = str(env.get(key, "") or "").strip()
    if not raw:
        return default
    val = int(raw)
    if val < min_val:
        raise ValueError(f"{key} must be >= {min_val}, got {val}")
    return val


def _env_float(env: Mapping[str, str], key: str, default: float, *, min_val: float) -> float:
    raw = str(env.get(key, "") or "").strip()
    if not raw:
        return default
    val = float(raw)
    if not math.isfinite(val) or val < min_val:
        raise ValueError(f"{key} must be finite and >= {min_val}, got {raw!r}")
    return val


def _parse_keep_names(raw: str | None) -> frozenset[str]:
    if not raw:
        return frozenset()
    return frozenset(part.strip() for part in str(raw).split(",") if part.strip())


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def _extract_message_text(msg: Mapping[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            p["text"]
            for p in content
            if isinstance(p, Mapping) and p.get("type") == "text" and isinstance(p.get("text"), str)
        ]
        return " ".join(parts).strip()
    return ""


def extract_latest_user_query(body: Mapping[str, Any]) -> str:
    """Return the latest non-empty user message text from ``body['messages']``, or ``''``."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        return ""
    for msg in reversed(messages):
        if not isinstance(msg, Mapping):
            continue
        if str(msg.get("role") or "").strip().lower() != "user":
            continue
        text = _extract_message_text(msg)
        if text:
            return text
    return ""


def collect_history_tool_names(messages: Any) -> set[str]:
    """Collect every function/tool name referenced anywhere in ``messages``."""
    names: set[str] = set()
    if not isinstance(messages, list):
        return names
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "").strip().lower()
        if role in ("tool", "function"):
            name = msg.get("name")
            if isinstance(name, str) and name.strip():
                names.add(name.strip())
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                if not isinstance(tc, Mapping):
                    continue
                fn = tc.get("function")
                if isinstance(fn, Mapping):
                    fn_name = fn.get("name")
                    if isinstance(fn_name, str) and fn_name.strip():
                        names.add(fn_name.strip())
        fc = msg.get("function_call")
        if isinstance(fc, Mapping):
            fc_name = fc.get("name")
            if isinstance(fc_name, str) and fc_name.strip():
                names.add(fc_name.strip())
    return names


def is_tool_mentioned_in_text(name: str, text: str) -> bool:
    """Case-insensitive identifier-boundary match; short (<3-char) names match only call/backtick syntax."""
    if not name or not text:
        return False
    escaped = re.escape(name)
    if len(name) < _MIN_MENTION_NAME_LEN:
        pattern = rf"(?<![A-Za-z0-9_]){escaped}\(|`{escaped}`"
        return re.search(pattern, text, re.IGNORECASE) is not None
    pattern = rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])"
    return re.search(pattern, text, re.IGNORECASE) is not None


def _function_tool_name(tool: Any) -> str | None:
    if not isinstance(tool, Mapping) or tool.get("type") != "function":
        return None
    fn = tool.get("function")
    if not isinstance(fn, Mapping):
        return None
    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    return name.strip()


def format_tool_document(tool: Mapping[str, Any], *, max_chars: int = _MAX_DOC_CHARS) -> str:
    """Format an OpenAI function tool schema into a deterministic TinyCLIP-sized document."""
    fn = tool.get("function")
    if not isinstance(fn, Mapping):
        return ""
    name = _normalize_ws(str(fn.get("name") or ""))
    desc = _normalize_ws(str(fn.get("description") or ""))
    param_names: list[str] = []
    params = fn.get("parameters")
    if isinstance(params, Mapping):
        props = params.get("properties")
        if isinstance(props, Mapping):
            for key in props:
                if isinstance(key, str) and key.strip():
                    param_names.append(_normalize_ws(key))
                    if len(param_names) >= _MAX_PARAM_NAMES:
                        break
    params_suffix = f" [params: {', '.join(param_names)}]" if param_names else ""
    prefix = f"{name}: " if desc else name
    if desc and len(prefix) + len(params_suffix) < max_chars:
        avail_desc = max_chars - len(prefix) - len(params_suffix)
        trimmed_desc = desc[:avail_desc].rstrip()
        return f"{prefix}{trimmed_desc}{params_suffix}".strip()
    return f"{prefix}{desc}{params_suffix}"[:max_chars].strip()


_BODY_SCOPE_KEYS = ("user", "session_id", "conversation_id")
_META_SCOPE_KEYS = ("session_id", "conversation_id", "user_id")


def _extract_caller_scope(body: Mapping[str, Any]) -> dict[str, str]:
    scope: dict[str, str] = {}
    for key in _BODY_SCOPE_KEYS:
        val = body.get(key)
        if isinstance(val, str) and val.strip():
            scope[key] = val.strip()
    meta = body.get("metadata")
    if isinstance(meta, Mapping):
        for key in _META_SCOPE_KEYS:
            val = meta.get(key)
            if isinstance(val, str) and val.strip():
                scope[f"metadata.{key}"] = val.strip()
    return scope


def _extract_session_info(body: Mapping[str, Any], tools: Sequence[Any]) -> tuple[str, bool] | None:
    """Return ``(session_key, is_followup_turn)`` from full catalog + caller scope + root."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        return None
    leading_system: list[list[str]] = []
    first_user: str | None = None
    non_system_count = 0
    post_first_user_count = 0
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "").strip().lower()
        if role in ("system", "developer"):
            if non_system_count == 0:
                leading_system.append([role, _normalize_ws(_extract_message_text(msg))])
            continue
        non_system_count += 1
        if first_user is not None:
            post_first_user_count += 1
        elif role == "user":
            text = _normalize_ws(_extract_message_text(msg))
            if text:
                first_user = text
    if not first_user:
        return None
    catalog_digest = hashlib.sha256(
        json.dumps(list(tools), sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()
    payload = json.dumps(
        {
            "catalog": catalog_digest,
            "scope": _extract_caller_scope(body),
            "system": leading_system,
            "first_user": first_user,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest(), post_first_user_count >= 1


def _should_bypass_tool_choice(tool_choice: Any) -> bool:
    if isinstance(tool_choice, str) and tool_choice.strip().lower() == "none":
        return True
    return isinstance(tool_choice, Mapping)


def _parse_rerank_scores(raw_bytes: bytes, doc_count: int) -> list[tuple[int, float]] | None:
    """Validate a Hailo Hub ``/v1/rerank`` response and return ``[(index, score), ...]``."""
    if doc_count <= 0:
        return None
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, TypeError, RecursionError):
        return None
    if not isinstance(doc, Mapping):
        return None
    results = doc.get("results")
    if not isinstance(results, list) or len(results) != doc_count:
        return None

    seen: set[int] = set()
    parsed: list[tuple[int, float]] = []
    for entry in results:
        if not isinstance(entry, Mapping):
            return None
        idx_raw = entry.get("index")
        if isinstance(idx_raw, bool) or not isinstance(idx_raw, int) or not 0 <= idx_raw < doc_count:
            return None
        if idx_raw in seen:
            return None
        seen.add(idx_raw)
        score_raw = entry.get("relevance_score")
        if isinstance(score_raw, bool) or not isinstance(score_raw, (int, float)):
            return None
        try:
            score = float(score_raw)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(score):
            return None
        parsed.append((idx_raw, score))
    return parsed


@dataclass(frozen=True)
class ToolPruneResult:
    """Outcome and telemetry summary for a single ``prune_request`` call."""

    pruned: bool
    bypassed: bool
    fail_open: bool
    total_tools: int
    kept_tools: int
    pruned_tools: int
    pinned_tools: int
    elapsed_ms: float
    reason: str
    sticky: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "pruned": self.pruned,
            "bypassed": self.bypassed,
            "fail_open": self.fail_open,
            "total_tools": self.total_tools,
            "kept_tools": self.kept_tools,
            "pruned_tools": self.pruned_tools,
            "pinned_tools": self.pinned_tools,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "reason": self.reason,
            "sticky": self.sticky,
        }

    def response_headers(self) -> dict[str, str]:
        headers = {
            "X-NeuralSplice-NPU-Tools-Total": str(self.total_tools),
            "X-NeuralSplice-NPU-Tools-Kept": str(self.kept_tools),
            "X-NeuralSplice-NPU-Tools-Pruned": str(self.pruned_tools),
            "X-NeuralSplice-NPU-Tools-Pinned": str(self.pinned_tools),
            "X-NeuralSplice-NPU-Tool-Prune-Ms": f"{self.elapsed_ms:.2f}",
        }
        if self.pruned and self.sticky:
            headers["X-NeuralSplice-NPU-Tools-Sticky"] = self.sticky
        return headers


class NpuToolSetPruner:
    """Hailo-10H NPU agentic tool-set pruner backed by ``POST /v1/rerank``."""

    def __init__(
        self,
        *,
        hub_url: str = DEFAULT_HUB_URL,
        top_k: int = DEFAULT_TOP_K,
        min_tools: int = DEFAULT_MIN_TOOLS,
        model: str = DEFAULT_MODEL,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        always_keep_names: Iterable[str] | None = None,
        enabled: bool = True,
        sticky: bool = DEFAULT_STICKY,
        sticky_max_sessions: int = DEFAULT_STICKY_MAX_SESSIONS,
        sticky_ttl_s: float = DEFAULT_STICKY_TTL_S,
        sticky_top_check: int = DEFAULT_STICKY_TOP_CHECK,
        clock: Callable[[], float] | None = None,
    ) -> None:
        clean_url = str(hub_url or "").strip().rstrip("/")
        if not clean_url or not clean_url.startswith(("http://", "https://")):
            raise ValueError(f"hub_url must start with http:// or https://, got {hub_url!r}")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"top_k must be an integer >= 1, got {top_k!r}")
        if isinstance(min_tools, bool) or not isinstance(min_tools, int) or min_tools < 2:
            raise ValueError(f"min_tools must be an integer >= 2, got {min_tools!r}")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(float(timeout_s))
            or float(timeout_s) <= 0.0
        ):
            raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s!r}")
        if isinstance(sticky_max_sessions, bool) or not isinstance(sticky_max_sessions, int) or sticky_max_sessions < 1:
            raise ValueError(f"sticky_max_sessions must be an integer >= 1, got {sticky_max_sessions!r}")
        if (
            isinstance(sticky_ttl_s, bool)
            or not isinstance(sticky_ttl_s, (int, float))
            or not math.isfinite(float(sticky_ttl_s))
            or float(sticky_ttl_s) <= 0.0
        ):
            raise ValueError(f"sticky_ttl_s must be finite and > 0, got {sticky_ttl_s!r}")
        if isinstance(sticky_top_check, bool) or not isinstance(sticky_top_check, int) or sticky_top_check < 1:
            raise ValueError(f"sticky_top_check must be an integer >= 1, got {sticky_top_check!r}")
        if clock is not None and not callable(clock):
            raise ValueError("clock must be callable")
        clean_model = str(model or "").strip() or DEFAULT_MODEL

        self.hub_url = clean_url
        self.top_k = top_k
        self.min_tools = min_tools
        self.model = clean_model
        self.timeout_s = float(timeout_s)
        self.always_keep_names: frozenset[str] = (
            frozenset(n.strip() for n in always_keep_names if isinstance(n, str) and n.strip())
            if always_keep_names is not None
            else frozenset()
        )
        self.enabled = bool(enabled)
        self.sticky = bool(sticky)
        self.sticky_max_sessions = sticky_max_sessions
        self.sticky_ttl_s = float(sticky_ttl_s)
        self.sticky_top_check = sticky_top_check
        self._clock: Callable[[], float] = time.monotonic if clock is None else clock

        self._lock = threading.Lock()
        self._sticky_cache: OrderedDict[str, tuple[tuple[int, ...], float]] = OrderedDict()
        self._calls = 0
        self._pruned_requests = 0
        self._bypassed_requests = 0
        self._fail_open_count = 0
        self._total_tools_in = 0
        self._total_tools_kept = 0
        self._total_tools_dropped = 0
        self._rerank_calls = 0
        self._total_ms = 0.0
        self._last_ms = 0.0
        self._sticky_hits = 0
        self._sticky_refreshes = 0

    @classmethod
    def _build_from_env(cls, source: Mapping[str, str], *, enabled: bool) -> NpuToolSetPruner:
        hub_url = str(source.get("SPLICE_NPU_HUB_URL", "") or "").strip() or DEFAULT_HUB_URL
        top_k = _env_int(source, "SPLICE_NPU_TOOL_PRUNE_TOP_K", DEFAULT_TOP_K, min_val=1)
        min_tools = _env_int(source, "SPLICE_NPU_TOOL_PRUNE_MIN_TOOLS", DEFAULT_MIN_TOOLS, min_val=2)
        model = str(source.get("SPLICE_NPU_TOOL_PRUNE_MODEL", "") or "").strip() or DEFAULT_MODEL
        timeout_s = _env_float(source, "SPLICE_NPU_TOOL_PRUNE_TIMEOUT_S", DEFAULT_TIMEOUT_S, min_val=0.001)
        keep_names = _parse_keep_names(source.get("SPLICE_NPU_TOOL_KEEP_NAMES"))
        sticky = _env_bool(source, "SPLICE_NPU_TOOL_STICKY", DEFAULT_STICKY)
        sticky_max_sessions = _env_int(
            source, "SPLICE_NPU_TOOL_STICKY_MAX_SESSIONS", DEFAULT_STICKY_MAX_SESSIONS, min_val=1
        )
        sticky_ttl_s = _env_float(source, "SPLICE_NPU_TOOL_STICKY_TTL_S", DEFAULT_STICKY_TTL_S, min_val=0.001)
        return cls(
            hub_url=hub_url,
            top_k=top_k,
            min_tools=min_tools,
            model=model,
            timeout_s=timeout_s,
            always_keep_names=keep_names,
            enabled=enabled,
            sticky=sticky,
            sticky_max_sessions=sticky_max_sessions,
            sticky_ttl_s=sticky_ttl_s,
        )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> NpuToolSetPruner | None:
        """Build from ``SPLICE_NPU_TOOL_PRUNE*`` env vars when ``SPLICE_NPU_TOOL_PRUNE`` is truthy."""
        source = os.environ if env is None else env
        if not _env_truthy(source, "SPLICE_NPU_TOOL_PRUNE"):
            return None
        return cls._build_from_env(source, enabled=True)

    @classmethod
    def from_env_ondemand(cls, env: Mapping[str, str] | None = None) -> NpuToolSetPruner:
        """Build an enabled pruner for per-request header activation even when env default is off."""
        source = os.environ if env is None else env
        return cls._build_from_env(source, enabled=True)

    def note_bypass(self, tool_count: int = 0) -> None:
        n = max(0, int(tool_count))
        with self._lock:
            self._calls += 1
            self._bypassed_requests += 1
            self._total_tools_in += n
            self._total_tools_kept += n

    def _record_bypass(self, total_tools: int, pinned_tools: int, reason: str) -> ToolPruneResult:
        with self._lock:
            self._calls += 1
            self._bypassed_requests += 1
            self._total_tools_in += total_tools
            self._total_tools_kept += total_tools
        return ToolPruneResult(
            pruned=False,
            bypassed=True,
            fail_open=False,
            total_tools=total_tools,
            kept_tools=total_tools,
            pruned_tools=0,
            pinned_tools=pinned_tools,
            elapsed_ms=0.0,
            reason=reason,
        )

    def _record_fail_open(
        self,
        total_tools: int,
        pinned_tools: int,
        elapsed_ms: float,
        reason: str,
    ) -> ToolPruneResult:
        with self._lock:
            self._calls += 1
            self._fail_open_count += 1
            self._total_tools_in += total_tools
            self._total_tools_kept += total_tools
            self._rerank_calls += 1
            self._total_ms += elapsed_ms
            self._last_ms = elapsed_ms
        return ToolPruneResult(
            pruned=False,
            bypassed=False,
            fail_open=True,
            total_tools=total_tools,
            kept_tools=total_tools,
            pruned_tools=0,
            pinned_tools=pinned_tools,
            elapsed_ms=elapsed_ms,
            reason=reason,
        )

    def _post_rerank(self, query: str, documents: Sequence[str]) -> list[tuple[int, float]] | None:
        payload = {
            "model": self.model,
            "query": query,
            "documents": list(documents),
            "top_n": len(documents),
            "return_documents": False,
        }
        req = urllib.request.Request(
            f"{self.hub_url}/v1/rerank",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                return None
            raw = resp.read(_MAX_HTTP_BYTES + 1)
        if len(raw) > _MAX_HTTP_BYTES:
            return None
        return _parse_rerank_scores(raw, len(documents))

    def _partition_tools(
        self,
        tools: Sequence[Any],
        history_names: set[str],
        latest_user_text: str,
    ) -> tuple[set[int], list[int]]:
        """Partition tool indices into ``(pinned_indices, unpinned_candidate_indices)``."""
        pinned: set[int] = set()
        unpinned: list[int] = []
        for idx, tool in enumerate(tools):
            name = _function_tool_name(tool)
            if name is None:
                pinned.add(idx)
                continue
            if (
                name in history_names
                or name in self.always_keep_names
                or is_tool_mentioned_in_text(name, latest_user_text)
            ):
                pinned.add(idx)
            else:
                unpinned.append(idx)
        return pinned, unpinned

    def _unpinned_budget(self, pinned_count: int, unpinned_count: int) -> int:
        """Compute how many unpinned tools to keep alongside all pinned tools.

        - When ``pinned_count < top_k``: fill up to ``top_k`` total tools
          (``min(top_k - pinned_count, unpinned_count)``).
        - When ``pinned_count >= top_k``: still allow ``min(2, unpinned_count)``
          top-scoring fresh tools so deep multi-step loops can transition to new tools.
        """
        if pinned_count < self.top_k:
            return min(self.top_k - pinned_count, unpinned_count)
        return min(DEFAULT_MIN_FRESH_WHEN_FULL, unpinned_count)

    def _evict_expired_locked(self, now: float) -> None:
        expired = [key for key, (_, updated_at) in self._sticky_cache.items() if now - updated_at >= self.sticky_ttl_s]
        for key in expired:
            del self._sticky_cache[key]

    def _resolve_sticky_locked(
        self,
        session_key: str,
        tool_count: int,
        must_have: set[int],
        fresh_kept: tuple[int, ...],
        now: float,
        *,
        allow_hit: bool,
    ) -> tuple[tuple[int, ...], str]:
        self._evict_expired_locked(now)
        if allow_hit:
            prev = self._sticky_cache.get(session_key)
            if prev is not None:
                prev_kept, _ = prev
                if (
                    prev_kept
                    and len(prev_kept) == len(fresh_kept)
                    and all(0 <= idx < tool_count for idx in prev_kept)
                    and must_have.issubset(prev_kept)
                ):
                    self._sticky_cache[session_key] = (prev_kept, now)
                    self._sticky_cache.move_to_end(session_key)
                    self._sticky_hits += 1
                    return prev_kept, "hit"
                self._sticky_cache[session_key] = (fresh_kept, now)
                self._sticky_cache.move_to_end(session_key)
                self._sticky_refreshes += 1
                return fresh_kept, "refresh"

        self._sticky_cache[session_key] = (fresh_kept, now)
        self._sticky_cache.move_to_end(session_key)
        while len(self._sticky_cache) > self.sticky_max_sessions:
            self._sticky_cache.popitem(last=False)
        return fresh_kept, "seed"

    def prune_request(
        self,
        body: Mapping[str, Any],
        *,
        force: bool | None = None,
    ) -> tuple[Mapping[str, Any], ToolPruneResult]:
        """Return ``(effective_body, ToolPruneResult)`` without mutating ``body``."""
        tools = body.get("tools")
        tool_count = len(tools) if isinstance(tools, list) else 0

        if force is False or (force is None and not self.enabled):
            return body, self._record_bypass(tool_count, 0, "disabled")
        if not isinstance(tools, list) or tool_count <= self.min_tools:
            return body, self._record_bypass(tool_count, 0, "below_min_tools")
        if _should_bypass_tool_choice(body.get("tool_choice")):
            return body, self._record_bypass(tool_count, 0, "tool_choice")

        latest_user_text = extract_latest_user_query(body)
        if not latest_user_text:
            return body, self._record_bypass(tool_count, 0, "empty_query")

        history_names = collect_history_tool_names(body.get("messages"))
        pinned_indices, unpinned_indices = self._partition_tools(tools, history_names, latest_user_text)
        pinned_count = len(pinned_indices)
        budget = self._unpinned_budget(pinned_count, len(unpinned_indices))
        if budget >= len(unpinned_indices):
            return body, self._record_bypass(tool_count, pinned_count, "all_within_budget")

        session_info = _extract_session_info(body, tools) if self.sticky else None
        rerank_query = _normalize_ws(latest_user_text)[:_MAX_QUERY_CHARS]
        docs = [format_tool_document(tools[idx]) for idx in unpinned_indices]

        t0 = time.perf_counter()
        try:
            scored = self._post_rerank(rerank_query, docs)
        except (OSError, ValueError, TypeError, urllib.error.URLError, http.client.HTTPException):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return body, self._record_fail_open(tool_count, pinned_count, elapsed_ms, "hub_error")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if scored is None or len(scored) != len(unpinned_indices):
            return body, self._record_fail_open(tool_count, pinned_count, elapsed_ms, "invalid_response")

        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        selected_orig = {unpinned_indices[doc_idx] for doc_idx, _ in scored[:budget]}
        fresh_kept = tuple(sorted(pinned_indices | selected_orig))
        check_count = min(self.sticky_top_check, budget, len(scored))
        must_have = pinned_indices | {unpinned_indices[doc_idx] for doc_idx, _ in scored[:check_count]}

        with self._lock:
            if self.sticky and session_info is not None:
                session_key, is_followup = session_info
                final_kept, sticky_status = self._resolve_sticky_locked(
                    session_key,
                    tool_count,
                    must_have,
                    fresh_kept,
                    self._clock(),
                    allow_hit=is_followup,
                )
            else:
                final_kept, sticky_status = fresh_kept, ""
            kept_count = len(final_kept)
            dropped_count = tool_count - kept_count
            self._calls += 1
            if dropped_count > 0:
                self._pruned_requests += 1
            self._total_tools_in += tool_count
            self._total_tools_kept += kept_count
            self._total_tools_dropped += dropped_count
            self._rerank_calls += 1
            self._total_ms += elapsed_ms
            self._last_ms = elapsed_ms

        new_body = dict(body)
        new_body["tools"] = [tools[idx] for idx in final_kept]

        return new_body, ToolPruneResult(
            pruned=dropped_count > 0,
            bypassed=False,
            fail_open=False,
            total_tools=tool_count,
            kept_tools=kept_count,
            pruned_tools=dropped_count,
            pinned_tools=pinned_count,
            elapsed_ms=elapsed_ms,
            reason="pruned",
            sticky=sticky_status,
        )

    def stats(self) -> dict[str, Any]:
        """Return thread-safe runtime counters and configuration."""
        with self._lock:
            if self.sticky:
                self._evict_expired_locked(self._clock())
            avg_ms = (self._total_ms / self._rerank_calls) if self._rerank_calls else 0.0
            return {
                "enabled": self.enabled,
                "calls": self._calls,
                "pruned_requests": self._pruned_requests,
                "bypassed_requests": self._bypassed_requests,
                "fail_open_count": self._fail_open_count,
                "total_tools_in": self._total_tools_in,
                "total_tools_kept": self._total_tools_kept,
                "total_tools_dropped": self._total_tools_dropped,
                "last_ms": round(self._last_ms, 3),
                "avg_ms": round(avg_ms, 3),
                "top_k": self.top_k,
                "min_tools": self.min_tools,
                "model": self.model,
                "sticky_enabled": self.sticky,
                "sticky_hits": self._sticky_hits,
                "sticky_refreshes": self._sticky_refreshes,
                "sticky_sessions": len(self._sticky_cache),
            }

    def telemetry(self) -> dict[str, Any]:
        """Alias for ``stats()`` used by ``FleetMeshRouter.npu_status()``."""
        return self.stats()
