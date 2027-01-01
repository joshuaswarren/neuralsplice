"""Invention #11: Hailo-10H NPU Tool-Call-Safe Multi-Turn Message-History Compactor.

Compacts long multi-turn agentic ``body["messages"]`` arrays (20-60+ individual
``user``/``assistant``/``tool`` messages where no single message hits the
single-message ``NpuSparseKvCompactor`` threshold) by atomic conversational turn
using the Hailo-10H Hub ``POST /v1/rerank`` endpoint (``tinyclip-rerank`` /
``rerank_fusion.hef``).

Protocol-safety invariants:
- Leading ``system``/``developer`` messages are always kept verbatim at the front;
  mid-conversation ``system``/``developer`` messages are pinned and never dropped.
- Never injects mid-conversation ``system`` messages (which strict Jinja chat
  templates reject with HTTP 400).
- Conversational turns start at ``user`` and keep every following ``assistant`` /
  ``tool`` / ``function`` exchange atomic; a safety span-merge pass guarantees
  every ``role="tool"`` ``tool_call_id`` stays in the exact same atomic group as
  its declaring ``assistant`` ``tool_calls[*].id`` (and legacy ``function_call``
  pairs stay atomic).
- Always preserves the first ``sink_turns`` and last ``recent_turns`` atomic
  groups, reconstructs kept messages in exact original chronological order,
  never mutates caller inputs in-place, and fails open on any Hub error or
  malformed/incomplete rerank response.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_HUB_URL = "http://127.0.0.1:8895"
DEFAULT_MIN_CHARS = 12000
DEFAULT_KEEP_RATIO = 0.35
DEFAULT_SINK_TURNS = 1
DEFAULT_RECENT_TURNS = 3
DEFAULT_MODEL = "hailo-rerank"
DEFAULT_TIMEOUT_S = 0.75

_MAX_DOC_CHARS = 300
_MAX_QUERY_CHARS = 512
_MAX_TOOL_NAMES = 6
_MAX_HTTP_BYTES = 16 * 1024 * 1024
_SYSTEM_ROLES = frozenset({"system", "developer"})
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})


def _env_truthy(env: Mapping[str, str], key: str) -> bool:
    return str(env.get(key, "") or "").strip().lower() in _TRUTHY_ENV


def _env_int(env: Mapping[str, str], key: str, default: int, *, min_val: int) -> int:
    raw = str(env.get(key, "") or "").strip()
    if not raw:
        return default
    val = int(raw)
    if val < min_val:
        raise ValueError(f"{key} must be >= {min_val}, got {val}")
    return val


def _env_float(
    env: Mapping[str, str],
    key: str,
    default: float,
    *,
    min_val: float,
    max_val: float | None = None,
    strict_min: bool = False,
) -> float:
    raw = str(env.get(key, "") or "").strip()
    if not raw:
        return default
    val = float(raw)
    below = (val <= min_val) if strict_min else (val < min_val)
    above = max_val is not None and val > max_val
    if not math.isfinite(val) or below or above:
        op = ">" if strict_min else ">="
        hi = f" and <= {max_val}" if max_val is not None else ""
        raise ValueError(f"{key} must be finite, {op} {min_val}{hi}, got {raw!r}")
    return val


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def _msg_role(msg: Any) -> str:
    if not isinstance(msg, Mapping):
        return ""
    return str(msg.get("role") or "").strip().lower()


def _extract_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            p["text"]
            for p in content
            if isinstance(p, Mapping) and p.get("type") == "text" and isinstance(p.get("text"), str)
        ]
        return " ".join(parts)
    return ""


def _message_char_count(msg: Any) -> int:
    if not isinstance(msg, Mapping):
        return len(str(msg))
    total = len(_extract_content_text(msg.get("content")))
    rc = msg.get("reasoning_content")
    if isinstance(rc, str):
        total += len(rc)
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list):
        for tc in tool_calls:
            if not isinstance(tc, Mapping):
                continue
            fn = tc.get("function")
            if isinstance(fn, Mapping):
                name = fn.get("name")
                args = fn.get("arguments")
                if isinstance(name, str):
                    total += len(name)
                if isinstance(args, str):
                    total += len(args)
    fc = msg.get("function_call")
    if isinstance(fc, Mapping):
        name = fc.get("name")
        args = fc.get("arguments")
        if isinstance(name, str):
            total += len(name)
        if isinstance(args, str):
            total += len(args)
    return total


def _messages_char_count(messages: Sequence[Any]) -> int:
    return sum(_message_char_count(m) for m in messages)


def extract_latest_user_query(body: Mapping[str, Any]) -> str:
    """Return the latest non-empty user message text from ``body['messages']``, or ``''``."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        return ""
    for msg in reversed(messages):
        if _msg_role(msg) != "user":
            continue
        text = _extract_content_text(msg.get("content")).strip()
        if text:
            return text
    return ""


@dataclass(frozen=True)
class TurnGroup:
    """Atomic slice of message indices that must be kept or dropped together."""

    indices: tuple[int, ...]
    pinned: bool = False


def _merge_group_spans(
    raw_groups: list[tuple[list[int], bool]],
    spans: Sequence[tuple[int, int]],
) -> list[TurnGroup]:
    n = len(raw_groups)
    if not n:
        return []
    span_end = list(range(n))
    for lo, hi in spans:
        if 0 <= lo < hi < n and hi > span_end[lo]:
            span_end[lo] = hi

    merged: list[TurnGroup] = []
    i = 0
    while i < n:
        end = span_end[i]
        j = i
        while j < end:
            j += 1
            if span_end[j] > end:
                end = span_end[j]
        indices: list[int] = []
        pinned = False
        for k in range(i, end + 1):
            g_indices, g_pinned = raw_groups[k]
            indices.extend(g_indices)
            pinned = pinned or g_pinned
        merged.append(TurnGroup(indices=tuple(indices), pinned=pinned))
        i = end + 1
    return merged


def _collect_tool_spans(
    messages: Sequence[Any],
    raw_groups: Sequence[tuple[list[int], bool]],
) -> tuple[list[tuple[int, int]], bool]:
    """Collect cross-group tool/function spans and report ``ambiguous=True`` on unsafe pairing."""
    spans: list[tuple[int, int]] = []
    declared_by_id: dict[str, int] = {}
    answered_ids: set[str] = set()
    pending_fc: tuple[int, str | None] | None = None
    for g_idx, (indices, _) in enumerate(raw_groups):
        for m_idx in indices:
            msg = messages[m_idx]
            role = _msg_role(msg)
            if role == "assistant":
                tool_calls = msg.get("tool_calls")
                if isinstance(tool_calls, list):
                    for tc in tool_calls:
                        if not isinstance(tc, Mapping):
                            return [], True
                        tc_id = tc.get("id")
                        if not isinstance(tc_id, str) or not tc_id.strip():
                            return [], True
                        key = tc_id.strip()
                        if key in declared_by_id:
                            return [], True
                        declared_by_id[key] = g_idx
                fc = msg.get("function_call")
                if isinstance(fc, Mapping):
                    if pending_fc is not None:
                        return [], True
                    fc_name = fc.get("name")
                    norm_fc_name = fc_name.strip() if isinstance(fc_name, str) and fc_name.strip() else None
                    pending_fc = (g_idx, norm_fc_name)
            elif role == "tool":
                tc_id = msg.get("tool_call_id")
                if not isinstance(tc_id, str) or not tc_id.strip():
                    return [], True
                key = tc_id.strip()
                decl_g = declared_by_id.get(key)
                if decl_g is None or key in answered_ids:
                    return [], True
                answered_ids.add(key)
                if decl_g != g_idx:
                    spans.append((decl_g, g_idx))
            elif role == "function":
                if pending_fc is None:
                    return [], True
                pending_g, pending_name = pending_fc
                resp_name = msg.get("name")
                norm_resp_name = resp_name.strip() if isinstance(resp_name, str) and resp_name.strip() else None
                if pending_name is not None and norm_resp_name != pending_name:
                    return [], True
                if pending_g != g_idx:
                    spans.append((pending_g, g_idx))
                pending_fc = None
    return spans, False


def _group_messages_checked(messages: Sequence[Any]) -> tuple[list[int], list[TurnGroup], bool]:
    """Partition ``messages`` into ``(leading_system_indices, atomic_turn_groups, ambiguous_tools)``."""
    lead_end = 0
    while lead_end < len(messages) and _msg_role(messages[lead_end]) in _SYSTEM_ROLES:
        lead_end += 1
    leading = list(range(lead_end))

    raw_groups: list[tuple[list[int], bool]] = []
    cur_indices: list[int] = []
    cur_pinned = False

    def _flush() -> None:
        nonlocal cur_indices, cur_pinned
        if cur_indices:
            raw_groups.append((cur_indices, cur_pinned))
            cur_indices = []
            cur_pinned = False

    for idx in range(lead_end, len(messages)):
        role = _msg_role(messages[idx])
        if role == "user":
            _flush()
            cur_indices = [idx]
            cur_pinned = False
            continue
        if role in _SYSTEM_ROLES:
            if not cur_indices:
                cur_indices = [idx]
                cur_pinned = True
            else:
                cur_indices.append(idx)
                cur_pinned = True
            continue
        if not cur_indices:
            cur_indices = [idx]
            cur_pinned = False
        else:
            cur_indices.append(idx)
    _flush()

    spans, ambiguous = _collect_tool_spans(messages, raw_groups)
    if ambiguous:
        return leading, [TurnGroup(indices=tuple(idxs), pinned=p) for idxs, p in raw_groups], True
    return leading, _merge_group_spans(raw_groups, spans), False


def group_messages_into_turns(messages: Sequence[Any]) -> tuple[list[int], list[TurnGroup]]:
    """Partition ``messages`` into ``(leading_system_indices, atomic_turn_groups)``.

    Every atomic turn starts at a ``user`` message and keeps all following
    ``assistant`` / ``tool`` / ``function`` messages (plus any mid-turn
    ``system``/``developer`` messages, which pin the containing turn) together;
    any cross-boundary ``tool_call_id`` or legacy ``function_call`` spans are
    merged atomically.
    """
    leading, groups, _ = _group_messages_checked(messages)
    return leading, groups


def _extract_turn_tool_names(turn_messages: Sequence[Any]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()

    def _add(raw: Any) -> None:
        if not isinstance(raw, str):
            return
        clean = _normalize_ws(raw)
        if clean and clean not in seen and len(names) < _MAX_TOOL_NAMES:
            seen.add(clean)
            names.append(clean)

    for msg in turn_messages:
        if not isinstance(msg, Mapping):
            continue
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                if isinstance(tc, Mapping) and isinstance(tc.get("function"), Mapping):
                    _add(tc["function"].get("name"))
        fc = msg.get("function_call")
        if isinstance(fc, Mapping):
            _add(fc.get("name"))
        if _msg_role(msg) in ("tool", "function"):
            _add(msg.get("name"))
    return names


def _allocate_segment_budgets(texts: Sequence[str], total_budget: int) -> list[int]:
    """Distribute ``total_budget`` across segments, giving slack from short items to longer ones."""
    n = len(texts)
    if n == 0 or total_budget <= 0:
        return [0] * n
    lengths = [len(t) for t in texts]
    if sum(lengths) <= total_budget:
        return lengths

    alloc = [0] * n
    remaining_indices = list(range(n))
    rem_budget = total_budget
    while remaining_indices and rem_budget > 0:
        share = max(1, rem_budget // len(remaining_indices))
        next_rem: list[int] = []
        progressed = False
        for idx in remaining_indices:
            need = lengths[idx] - alloc[idx]
            if need <= share:
                alloc[idx] += need
                rem_budget -= need
                progressed = True
            else:
                next_rem.append(idx)
        if not progressed:
            base, extra = divmod(rem_budget, len(next_rem))
            for pos, idx in enumerate(next_rem):
                alloc[idx] += base + (1 if pos < extra else 0)
            rem_budget = 0
            break
        remaining_indices = next_rem
    return alloc


def format_turn_document(turn_messages: Sequence[Any], *, max_chars: int = _MAX_DOC_CHARS) -> str:
    """Format an atomic turn group into a deterministic TinyCLIP-sized document (<= ``max_chars``)."""
    user_parts: list[str] = []
    asst_parts: list[str] = []
    tool_parts: list[str] = []
    other_parts: list[str] = []

    for msg in turn_messages:
        if not isinstance(msg, Mapping):
            txt = _normalize_ws(str(msg))
            if txt:
                other_parts.append(txt)
            continue
        role = _msg_role(msg)
        txt = _normalize_ws(_extract_content_text(msg.get("content")))
        if not txt:
            continue
        if role == "user":
            user_parts.append(txt)
        elif role == "assistant":
            asst_parts.append(txt)
        elif role in ("tool", "function"):
            tool_parts.append(txt)
        else:
            other_parts.append(txt)

    tool_names = _extract_turn_tool_names(turn_messages)
    prefix = ""
    if tool_names:
        raw_tag = f"[tools: {', '.join(tool_names)}]"
        max_prefix = min(72, max(20, max_chars // 3))
        if len(raw_tag) > max_prefix:
            raw_tag = raw_tag[: max_prefix - 1].rstrip(", ") + "]"
        prefix = raw_tag

    labeled: list[tuple[str, str]] = []
    if user_parts:
        labeled.append(("U: ", " ".join(user_parts)))
    if asst_parts:
        labeled.append(("A: ", " ".join(asst_parts)))
    if tool_parts:
        labeled.append(("T: ", " ".join(tool_parts)))
    if not labeled and other_parts:
        labeled.append(("", " ".join(other_parts)))

    if not labeled:
        return prefix[:max_chars].strip()

    sep = " | "
    prefix_overhead = (len(prefix) + 1) if prefix else 0
    overhead = prefix_overhead + sum(len(lbl) for lbl, _ in labeled) + len(sep) * (len(labeled) - 1)
    avail = max(0, max_chars - overhead)
    budgets = _allocate_segment_budgets([txt for _, txt in labeled], avail)

    rendered = [f"{lbl}{txt[:b].rstrip()}" for (lbl, txt), b in zip(labeled, budgets, strict=True) if b > 0]
    body_str = sep.join(rendered)
    if prefix and body_str:
        return f"{prefix} {body_str}"[:max_chars].strip()
    return (prefix or body_str)[:max_chars].strip()


def _parse_rerank_scores(raw_bytes: bytes, doc_count: int) -> list[tuple[int, float]] | None:
    """Validate a Hailo Hub ``/v1/rerank`` response requiring complete coverage over ``doc_count``."""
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
class TurnCompactResult:
    """Outcome and telemetry summary for a single ``compact_request`` call."""

    compacted: bool
    bypassed: bool
    fail_open: bool
    total_turns: int
    kept_turns: int
    dropped_turns: int
    chars_before: int
    chars_after: int
    elapsed_ms: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "compacted": self.compacted,
            "bypassed": self.bypassed,
            "fail_open": self.fail_open,
            "total_turns": self.total_turns,
            "kept_turns": self.kept_turns,
            "dropped_turns": self.dropped_turns,
            "chars_before": self.chars_before,
            "chars_after": self.chars_after,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "reason": self.reason,
        }

    def response_headers(self) -> dict[str, str]:
        return {
            "X-NeuralSplice-NPU-Turns-Total": str(self.total_turns),
            "X-NeuralSplice-NPU-Turns-Kept": str(self.kept_turns),
            "X-NeuralSplice-NPU-Turns-Dropped": str(self.dropped_turns),
            "X-NeuralSplice-NPU-Turn-Compact-Ms": f"{self.elapsed_ms:.2f}",
        }


class NpuTurnCompactor:
    """Hailo-10H NPU tool-call-safe multi-turn message-history compactor."""

    def __init__(
        self,
        *,
        hub_url: str = DEFAULT_HUB_URL,
        min_chars: int = DEFAULT_MIN_CHARS,
        keep_ratio: float = DEFAULT_KEEP_RATIO,
        sink_turns: int = DEFAULT_SINK_TURNS,
        recent_turns: int = DEFAULT_RECENT_TURNS,
        model: str = DEFAULT_MODEL,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        enabled: bool = True,
    ) -> None:
        clean_url = str(hub_url or "").strip().rstrip("/")
        if not clean_url or not clean_url.startswith(("http://", "https://")):
            raise ValueError(f"hub_url must start with http:// or https://, got {hub_url!r}")
        if isinstance(min_chars, bool) or not isinstance(min_chars, int) or min_chars < 512:
            raise ValueError(f"min_chars must be an integer >= 512, got {min_chars!r}")
        if (
            isinstance(keep_ratio, bool)
            or not isinstance(keep_ratio, (int, float))
            or not math.isfinite(float(keep_ratio))
            or not (0.0 < float(keep_ratio) <= 1.0)
        ):
            raise ValueError(f"keep_ratio must be finite and in (0.0, 1.0], got {keep_ratio!r}")
        if isinstance(sink_turns, bool) or not isinstance(sink_turns, int) or sink_turns < 0:
            raise ValueError(f"sink_turns must be an integer >= 0, got {sink_turns!r}")
        if isinstance(recent_turns, bool) or not isinstance(recent_turns, int) or recent_turns < 1:
            raise ValueError(f"recent_turns must be an integer >= 1, got {recent_turns!r}")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(float(timeout_s))
            or float(timeout_s) <= 0.0
        ):
            raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s!r}")
        clean_model = str(model or "").strip() or DEFAULT_MODEL

        self.hub_url = clean_url
        self.min_chars = min_chars
        self.keep_ratio = float(keep_ratio)
        self.sink_turns = sink_turns
        self.recent_turns = recent_turns
        self.model = clean_model
        self.timeout_s = float(timeout_s)
        self.enabled = bool(enabled)

        self._lock = threading.Lock()
        self._calls = 0
        self._compacted_requests = 0
        self._bypassed_requests = 0
        self._fail_open_count = 0
        self._total_turns_in = 0
        self._total_turns_kept = 0
        self._total_turns_dropped = 0
        self._total_chars_before = 0
        self._total_chars_after = 0
        self._rerank_calls = 0
        self._total_ms = 0.0
        self._last_ms = 0.0

    @classmethod
    def _build_from_env(cls, source: Mapping[str, str], *, enabled: bool) -> NpuTurnCompactor:
        hub_url = str(source.get("SPLICE_NPU_HUB_URL", "") or "").strip() or DEFAULT_HUB_URL
        min_chars = _env_int(source, "SPLICE_NPU_TURN_COMPACT_MIN_CHARS", DEFAULT_MIN_CHARS, min_val=512)
        keep_ratio = _env_float(
            source,
            "SPLICE_NPU_TURN_COMPACT_KEEP_RATIO",
            DEFAULT_KEEP_RATIO,
            min_val=0.0,
            max_val=1.0,
            strict_min=True,
        )
        sink_turns = _env_int(source, "SPLICE_NPU_TURN_COMPACT_SINK_TURNS", DEFAULT_SINK_TURNS, min_val=0)
        recent_turns = _env_int(source, "SPLICE_NPU_TURN_COMPACT_RECENT_TURNS", DEFAULT_RECENT_TURNS, min_val=1)
        model = str(source.get("SPLICE_NPU_TURN_COMPACT_MODEL", "") or "").strip() or DEFAULT_MODEL
        timeout_s = _env_float(
            source, "SPLICE_NPU_TURN_COMPACT_TIMEOUT_S", DEFAULT_TIMEOUT_S, min_val=0.0, strict_min=True
        )
        return cls(
            hub_url=hub_url,
            min_chars=min_chars,
            keep_ratio=keep_ratio,
            sink_turns=sink_turns,
            recent_turns=recent_turns,
            model=model,
            timeout_s=timeout_s,
            enabled=enabled,
        )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> NpuTurnCompactor | None:
        """Build from ``SPLICE_NPU_TURN_COMPACT*`` env vars when ``SPLICE_NPU_TURN_COMPACT`` is truthy."""
        source = os.environ if env is None else env
        if not _env_truthy(source, "SPLICE_NPU_TURN_COMPACT"):
            return None
        return cls._build_from_env(source, enabled=True)

    @classmethod
    def from_env_ondemand(cls, env: Mapping[str, str] | None = None) -> NpuTurnCompactor:
        """Build an enabled compactor for per-request header activation even when env default is off."""
        source = os.environ if env is None else env
        return cls._build_from_env(source, enabled=True)

    def note_bypass(self, body: Mapping[str, Any] | None = None) -> None:
        total_turns = 0
        chars = 0
        if isinstance(body, Mapping):
            messages = body.get("messages")
            if isinstance(messages, list) and messages and all(isinstance(m, Mapping) for m in messages):
                _, groups = group_messages_into_turns(messages)
                total_turns = len(groups)
                chars = _messages_char_count(messages)
        with self._lock:
            self._calls += 1
            self._bypassed_requests += 1
            self._total_turns_in += total_turns
            self._total_turns_kept += total_turns
            self._total_chars_before += chars
            self._total_chars_after += chars

    def _record_bypass(self, total_turns: int, chars: int, reason: str) -> TurnCompactResult:
        with self._lock:
            self._calls += 1
            self._bypassed_requests += 1
            self._total_turns_in += total_turns
            self._total_turns_kept += total_turns
            self._total_chars_before += chars
            self._total_chars_after += chars
        return TurnCompactResult(
            compacted=False,
            bypassed=True,
            fail_open=False,
            total_turns=total_turns,
            kept_turns=total_turns,
            dropped_turns=0,
            chars_before=chars,
            chars_after=chars,
            elapsed_ms=0.0,
            reason=reason,
        )

    def _record_fail_open(
        self,
        total_turns: int,
        chars: int,
        elapsed_ms: float,
        reason: str,
    ) -> TurnCompactResult:
        with self._lock:
            self._calls += 1
            self._fail_open_count += 1
            self._total_turns_in += total_turns
            self._total_turns_kept += total_turns
            self._total_chars_before += chars
            self._total_chars_after += chars
            self._rerank_calls += 1
            self._total_ms += elapsed_ms
            self._last_ms = elapsed_ms
        return TurnCompactResult(
            compacted=False,
            bypassed=False,
            fail_open=True,
            total_turns=total_turns,
            kept_turns=total_turns,
            dropped_turns=0,
            chars_before=chars,
            chars_after=chars,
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

    def compact_request(
        self,
        body: Mapping[str, Any],
        *,
        force: bool | None = None,
    ) -> tuple[Mapping[str, Any], TurnCompactResult]:
        """Return ``(effective_body, TurnCompactResult)`` without mutating ``body``."""
        messages = body.get("messages")
        if force is False or (force is None and not self.enabled):
            if isinstance(messages, list) and messages and all(isinstance(m, Mapping) for m in messages):
                _, groups = group_messages_into_turns(messages)
                return body, self._record_bypass(len(groups), _messages_char_count(messages), "disabled")
            return body, self._record_bypass(0, 0, "disabled")

        if not isinstance(messages, list) or not messages:
            return body, self._record_bypass(0, 0, "invalid_messages")

        if not all(isinstance(m, Mapping) for m in messages):
            return body, self._record_bypass(0, 0, "malformed_messages")

        chars_before = _messages_char_count(messages)
        leading_indices, groups, ambiguous_tools = _group_messages_checked(messages)
        total_turns = len(groups)

        if ambiguous_tools:
            return body, self._record_bypass(total_turns, chars_before, "ambiguous_tool_pairing")

        if force is not True and chars_before < self.min_chars:
            return body, self._record_bypass(total_turns, chars_before, "below_min_chars")

        recent_start = max(0, total_turns - self.recent_turns)
        pinned_group_indices: set[int] = set()
        candidate_group_indices: list[int] = []
        for g_idx, group in enumerate(groups):
            if group.pinned or g_idx < self.sink_turns or g_idx >= recent_start:
                pinned_group_indices.add(g_idx)
            else:
                candidate_group_indices.append(g_idx)

        if len(candidate_group_indices) <= 1:
            return body, self._record_bypass(total_turns, chars_before, "too_few_turns")

        latest_user_text = extract_latest_user_query(body)
        if not latest_user_text:
            return body, self._record_bypass(total_turns, chars_before, "empty_query")

        keep_middle = max(1, math.ceil(len(candidate_group_indices) * self.keep_ratio))
        if keep_middle >= len(candidate_group_indices):
            return body, self._record_bypass(total_turns, chars_before, "all_within_budget")

        rerank_query = _normalize_ws(latest_user_text)[:_MAX_QUERY_CHARS]
        docs = [
            format_turn_document([messages[m_idx] for m_idx in groups[g_idx].indices])
            for g_idx in candidate_group_indices
        ]

        t0 = time.perf_counter()
        try:
            scored = self._post_rerank(rerank_query, docs)
        except (OSError, ValueError, TypeError, urllib.error.URLError, http.client.HTTPException):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return body, self._record_fail_open(total_turns, chars_before, elapsed_ms, "hub_error")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if scored is None or len(scored) != len(candidate_group_indices):
            return body, self._record_fail_open(total_turns, chars_before, elapsed_ms, "invalid_response")

        # Highest relevance first; break ties deterministically in favor of more recent turns.
        scored.sort(key=lambda pair: (-pair[1], -pair[0]))
        selected_groups = {candidate_group_indices[doc_idx] for doc_idx, _ in scored[:keep_middle]}
        keep_groups = pinned_group_indices | selected_groups

        compacted_messages: list[Any] = [messages[i] for i in leading_indices]
        for g_idx, group in enumerate(groups):
            if g_idx in keep_groups:
                for m_idx in group.indices:
                    compacted_messages.append(messages[m_idx])

        kept_turns = len(keep_groups)
        dropped_turns = total_turns - kept_turns
        chars_after = _messages_char_count(compacted_messages)

        new_body = dict(body)
        new_body["messages"] = compacted_messages

        with self._lock:
            self._calls += 1
            if dropped_turns > 0:
                self._compacted_requests += 1
            self._total_turns_in += total_turns
            self._total_turns_kept += kept_turns
            self._total_turns_dropped += dropped_turns
            self._total_chars_before += chars_before
            self._total_chars_after += chars_after
            self._rerank_calls += 1
            self._total_ms += elapsed_ms
            self._last_ms = elapsed_ms

        return new_body, TurnCompactResult(
            compacted=dropped_turns > 0,
            bypassed=False,
            fail_open=False,
            total_turns=total_turns,
            kept_turns=kept_turns,
            dropped_turns=dropped_turns,
            chars_before=chars_before,
            chars_after=chars_after,
            elapsed_ms=elapsed_ms,
            reason="compacted",
        )

    def stats(self) -> dict[str, Any]:
        """Return thread-safe runtime counters and configuration."""
        with self._lock:
            avg_ms = (self._total_ms / self._rerank_calls) if self._rerank_calls else 0.0
            return {
                "enabled": self.enabled,
                "calls": self._calls,
                "compacted_requests": self._compacted_requests,
                "bypassed_requests": self._bypassed_requests,
                "fail_open_count": self._fail_open_count,
                "total_turns_in": self._total_turns_in,
                "total_turns_kept": self._total_turns_kept,
                "total_turns_dropped": self._total_turns_dropped,
                "total_chars_before": self._total_chars_before,
                "total_chars_after": self._total_chars_after,
                "last_ms": round(self._last_ms, 3),
                "avg_ms": round(avg_ms, 3),
                "min_chars": self.min_chars,
                "keep_ratio": self.keep_ratio,
                "sink_turns": self.sink_turns,
                "recent_turns": self.recent_turns,
                "model": self.model,
            }

    def telemetry(self) -> dict[str, Any]:
        """Alias for ``stats()`` used by ``FleetMeshRouter.npu_status()``."""
        return self.stats()
