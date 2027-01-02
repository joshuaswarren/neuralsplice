"""Invention #13: Closed-Loop Proactive Anti-Spiral Sampler Nudging.

Pure-stdlib controller (zero ``numpy`` imports) wired to ``NpuStreamWatchdog``
to reduce mid-stream degeneration spirals before tokens are wasted:

- Closed-loop session/model spiral memory: bounded thread-safe LRU
  (``max_sessions=512``, ``ttl_s=1800.0``, injectable ``clock``) keyed by
  ``(model_key, session_root_hash)`` plus bounded per-model rolling history.
  Whenever ``NpuStreamWatchdog`` detects a spiral on a request,
  ``FleetMeshRouter`` calls ``record_spiral(body, model=...)`` so subsequent
  turns in that session immediately receive calibrated anti-spiral nudges.
- Fast O(N) bounded structural prompt risk scoring (scanning at most the last
  4096 chars of trailing content) detecting long multi-turn/tool prompts,
  explicit repetitive-generation asks, and high n-gram self-repetition already
  present in the trailing prompt or assistant history.
- Strict safety invariants:
  - Deterministic/greedy callers (``temperature <= 0``, ``top_p <= 0``,
    ``top_k == 1``, ``greedy=True``, ``do_sample=False``) bypass cleanly unless
    explicitly forced (``force=True``).
  - Never overwrites caller-supplied ``presence_penalty`` or
    ``frequency_penalty`` (only injects missing/``None`` fields).
  - Uses strictly standard OpenAI ``presence_penalty`` and
    ``frequency_penalty`` (capped at ``<= 0.60`` / ``<= 0.45``) so every
    OpenAI-compatible backend accepts the payload without HTTP 400.
  - Never mutates caller ``body`` in-place.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

DEFAULT_MAX_SESSIONS = 512
DEFAULT_TTL_S = 1800.0
DEFAULT_MODERATE_THRESHOLD = 0.55
DEFAULT_HIGH_THRESHOLD = 0.80

MODERATE_PRESENCE_PENALTY = 0.15
MODERATE_FREQUENCY_PENALTY = 0.10
HIGH_PRESENCE_PENALTY = 0.35
HIGH_FREQUENCY_PENALTY = 0.25
REPEAT_SPIRAL_PRESENCE_PENALTY = 0.50
REPEAT_SPIRAL_FREQUENCY_PENALTY = 0.35
MAX_PRESENCE_PENALTY = 0.60
MAX_FREQUENCY_PENALTY = 0.45

_LONG_PROMPT_CHARS = 12_000
_VERY_LONG_PROMPT_CHARS = 24_000
_LONG_PROMPT_MESSAGES = 10
_VERY_LONG_PROMPT_MESSAGES = 20
_TAIL_SCAN_CHARS = 4096
_TAIL_MAX_WORDS = 256
_MAX_MODEL_SPIRAL_EVENTS = 64

_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
_BODY_SCOPE_KEYS = ("user", "session", "session_id", "conversation_id")
_META_SCOPE_KEYS = ("session", "session_id", "conversation_id", "user_id")
_HEADER_SCOPE_KEYS = ("x-session-id", "x-conversation-id")
_SYSTEM_ROLES = frozenset({"system", "developer"})

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_REPETITIVE_ASK_RE = re.compile(
    r"\b(?:"
    r"(?:large|full|complete|exhaustive|comprehensive|detailed|massive|long)\s+"
    r"(?:markdown\s+)?(?:table|csv|list|json\s+array|enumeration|log|logs|rows?|entries|items)"
    r"|(?:line[- ]by[- ]line|row[- ]by[- ]row|item[- ]by[- ]item|token[- ]by[- ]token|entry[- ]by[- ]entry)"
    r"|(?:json\s+array|markdown\s+table|exhaustive\s+list|long\s+enumeration|"
    r"every\s+single\s+(?:line|row|entry|item))"
    r"|(?:generate|output|list|produce|write|print|enumerate|emit)\b[^\n]{0,60}"
    r"\b(?:[2-9]\d|\d{3,})\s+(?:rows?|items?|entries|lines?|objects?|records?|examples?|cases?)"
    r")\b",
    re.IGNORECASE,
)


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


def _is_greedy_sampling(body: Mapping[str, Any]) -> bool:
    """Pure-stdlib greedy sampling check matching NpuStreamWatchdog's 0-ULP guard."""
    if body.get("greedy") is True or body.get("do_sample") is False:
        return True
    for key, op in (("temperature", "le0"), ("top_p", "le0"), ("top_k", "eq1")):
        raw = body.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(val):
            continue
        if (op == "le0" and val <= 0.0) or (op == "eq1" and val == 1.0):
            return True
    return False


def _extract_caller_scope(
    body: Mapping[str, Any],
    headers: Mapping[str, str] | None = None,
) -> dict[str, str]:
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
    if headers:
        for raw_k, raw_v in headers.items():
            lk = str(raw_k).strip().lower()
            if lk in _HEADER_SCOPE_KEYS:
                val = str(raw_v or "").strip()
                if val:
                    scope[f"header.{lk}"] = val
    return scope


def _model_key_for(body: Mapping[str, Any], model: str | None = None) -> str:
    raw = model if model is not None else body.get("model")
    clean = str(raw or "").strip().lower()
    return clean or "default"


def _session_root_hash(
    body: Mapping[str, Any],
    headers: Mapping[str, str] | None = None,
) -> str | None:
    """Collision-safe session root hash from caller scope + headers + leading system + first user turn."""
    scope = _extract_caller_scope(body, headers=headers)
    messages = body.get("messages")
    leading_system: list[list[str]] = []
    first_user: str | None = None

    if isinstance(messages, list) and messages:
        non_system_seen = False
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "").strip().lower()
            if role in _SYSTEM_ROLES:
                if not non_system_seen:
                    leading_system.append([role, _normalize_ws(_extract_content_text(msg.get("content")))[:4096]])
                continue
            non_system_seen = True
            if first_user is None and role == "user":
                text = _normalize_ws(_extract_content_text(msg.get("content")))
                if text:
                    first_user = text[:4096]
                    break
        if first_user is None and not scope:
            return None
    else:
        prompt = body.get("prompt")
        if isinstance(prompt, str) and prompt.strip():
            first_user = _normalize_ws(prompt[:4096])
        elif not scope:
            return None

    payload = json.dumps(
        {
            "scope": scope,
            "system": leading_system,
            "first_user": first_user or "",
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()


def _trailing_repetition_score(tail_text: str) -> float:
    """Bounded O(N) n-gram self-repetition detector over the last 4096 chars."""
    if not tail_text:
        return 0.0
    words = _WORD_RE.findall(tail_text[-_TAIL_SCAN_CHARS:].lower())
    if len(words) < 24:
        return 0.0
    tail = words[-_TAIL_MAX_WORDS:]
    n = len(tail)
    unique_ratio = len(set(tail)) / n

    trigrams = [tuple(tail[i : i + 3]) for i in range(n - 2)]
    total_3 = len(trigrams)
    if total_3 <= 0:
        return 0.0
    counts_3 = Counter(trigrams)
    max_3_freq = counts_3.most_common(1)[0][1]
    repeated_3_ratio = 1.0 - (len(counts_3) / total_3)

    if max_3_freq >= 5 or repeated_3_ratio >= 0.45 or unique_ratio < 0.28:
        return 0.85
    if max_3_freq >= 3 or repeated_3_ratio >= 0.25:
        return 0.55
    return 0.0


def _structural_risk_score(body: Mapping[str, Any]) -> tuple[float, tuple[str, ...]]:
    """Compute bounded O(N) structural spiral risk score in ``[0.0, 1.0]``."""
    score = 0.0
    indicators: list[str] = []

    messages = body.get("messages")
    total_chars = 0
    msg_count = 0
    has_tools = bool(body.get("tools") or body.get("functions"))
    latest_user = ""
    tail_chunks: list[str] = []

    if isinstance(messages, list):
        msg_count = len(messages)
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "").strip().lower()
            if role in ("tool", "function"):
                has_tools = True
            txt = _extract_content_text(msg.get("content"))
            total_chars += len(txt)
            rc = msg.get("reasoning_content")
            if isinstance(rc, str):
                total_chars += len(rc)
            if role == "user" and txt.strip():
                latest_user = txt
        # Walk backwards collecting at most _TAIL_SCAN_CHARS from trailing non-system messages.
        rem = _TAIL_SCAN_CHARS
        for msg in reversed(messages):
            if rem <= 0:
                break
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "").strip().lower()
            if role in _SYSTEM_ROLES:
                continue
            txt = _extract_content_text(msg.get("content"))
            if not txt:
                continue
            piece = txt[-rem:]
            tail_chunks.append(piece)
            rem -= len(piece)
        tail_chunks.reverse()
    else:
        prompt = body.get("prompt")
        if isinstance(prompt, str):
            total_chars = len(prompt)
            latest_user = prompt
            tail_chunks.append(prompt[-_TAIL_SCAN_CHARS:])

    if total_chars >= _VERY_LONG_PROMPT_CHARS or msg_count >= _VERY_LONG_PROMPT_MESSAGES:
        score += 0.65
        indicators.append("very_long_prompt")
    elif total_chars >= _LONG_PROMPT_CHARS or msg_count >= _LONG_PROMPT_MESSAGES:
        score += 0.55
        indicators.append("long_prompt")

    if has_tools and (total_chars >= _LONG_PROMPT_CHARS or msg_count >= _LONG_PROMPT_MESSAGES):
        score += 0.15
        indicators.append("tool_heavy")

    user_tail = latest_user[-_TAIL_SCAN_CHARS:] if latest_user else ""
    if user_tail and _REPETITIVE_ASK_RE.search(user_tail):
        score += 0.55
        indicators.append("repetitive_ask")

    tail_text = "\n".join(tail_chunks)[-_TAIL_SCAN_CHARS:]
    rep_score = _trailing_repetition_score(tail_text)
    if rep_score > 0.0:
        score += rep_score
        indicators.append("trailing_repetition")

    return min(1.0, round(score, 4)), tuple(indicators)


def _penalties_for_tier(risk_tier: str, session_spirals: int) -> tuple[float | None, float | None]:
    if risk_tier == "high":
        if session_spirals >= 2:
            step = 0.05 * (session_spirals - 2)
            pres = round(min(MAX_PRESENCE_PENALTY, REPEAT_SPIRAL_PRESENCE_PENALTY + step), 3)
            freq = round(min(MAX_FREQUENCY_PENALTY, REPEAT_SPIRAL_FREQUENCY_PENALTY + step), 3)
            return pres, freq
        return HIGH_PRESENCE_PENALTY, HIGH_FREQUENCY_PENALTY
    if risk_tier == "moderate":
        return MODERATE_PRESENCE_PENALTY, MODERATE_FREQUENCY_PENALTY
    return None, None


@dataclass
class _SessionSpiralState:
    spiral_count: int
    last_spiral_at: float


@dataclass(frozen=True)
class AntiSpiralDecision:
    """Outcome of scoring and optionally nudging sampling penalties for one request."""

    risk_tier: str
    reason: str
    applied: bool
    bypassed: bool
    greedy_bypassed: bool
    caller_preserved: bool
    structural_score: float
    session_spirals: int
    model_recent_spirals: int
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    indicators: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "risk_tier": self.risk_tier,
            "reason": self.reason,
            "applied": self.applied,
            "bypassed": self.bypassed,
            "greedy_bypassed": self.greedy_bypassed,
            "caller_preserved": self.caller_preserved,
            "structural_score": round(float(self.structural_score), 4),
            "session_spirals": self.session_spirals,
            "model_recent_spirals": self.model_recent_spirals,
            "presence_penalty": self.presence_penalty,
            "frequency_penalty": self.frequency_penalty,
            "indicators": list(self.indicators),
        }

    def response_headers(self) -> dict[str, str]:
        if not self.applied or self.risk_tier == "none":
            return {}
        return {
            "X-Splice-NPU-Anti-Spiral": self.risk_tier,
            "X-Splice-NPU-Anti-Spiral-Reason": self.reason,
        }


class NpuAntiSpiralSampler:
    """Closed-loop + structural anti-spiral sampler controller (pure stdlib)."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        max_models: int | None = None,
        ttl_s: float = DEFAULT_TTL_S,
        moderate_threshold: float = DEFAULT_MODERATE_THRESHOLD,
        high_threshold: float = DEFAULT_HIGH_THRESHOLD,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if isinstance(max_sessions, bool) or not isinstance(max_sessions, int) or max_sessions < 1:
            raise ValueError(f"max_sessions must be an integer >= 1, got {max_sessions!r}")
        eff_max_models = max_sessions if max_models is None else max_models
        if isinstance(eff_max_models, bool) or not isinstance(eff_max_models, int) or eff_max_models < 1:
            raise ValueError(f"max_models must be an integer >= 1, got {max_models!r}")
        if (
            isinstance(ttl_s, bool)
            or not isinstance(ttl_s, (int, float))
            or not math.isfinite(float(ttl_s))
            or float(ttl_s) <= 0.0
        ):
            raise ValueError(f"ttl_s must be finite and > 0, got {ttl_s!r}")
        if (
            isinstance(moderate_threshold, bool)
            or not isinstance(moderate_threshold, (int, float))
            or not math.isfinite(float(moderate_threshold))
            or not (0.0 < float(moderate_threshold) <= 1.0)
        ):
            raise ValueError(f"moderate_threshold must be finite in (0, 1], got {moderate_threshold!r}")
        if (
            isinstance(high_threshold, bool)
            or not isinstance(high_threshold, (int, float))
            or not math.isfinite(float(high_threshold))
            or not (float(moderate_threshold) <= float(high_threshold) <= 1.0)
        ):
            raise ValueError(
                f"high_threshold must be finite in [moderate_threshold, 1], got {high_threshold!r}"
            )
        if clock is not None and not callable(clock):
            raise ValueError("clock must be callable")

        self.enabled = bool(enabled)
        self.max_sessions = max_sessions
        self.max_models = eff_max_models
        self.ttl_s = float(ttl_s)
        self.moderate_threshold = float(moderate_threshold)
        self.high_threshold = float(high_threshold)
        self._clock: Callable[[], float] = time.monotonic if clock is None else clock

        self._lock = threading.Lock()
        self._sessions: OrderedDict[tuple[str, str], _SessionSpiralState] = OrderedDict()
        self._model_spirals: OrderedDict[str, deque[float]] = OrderedDict()

        self._requests = 0
        self._nudged = 0
        self._bypassed = 0
        self._greedy_bypassed = 0
        self._caller_preserved = 0
        self._session_feedback_events = 0
        self._tier_counts: dict[str, int] = {"none": 0, "moderate": 0, "high": 0}

    @staticmethod
    def is_greedy(body: Mapping[str, Any]) -> bool:
        """Absolute greedy-sampling guard (never alter deterministic callers)."""
        return _is_greedy_sampling(body)

    @classmethod
    def _build_from_env(cls, source: Mapping[str, str], *, enabled: bool) -> NpuAntiSpiralSampler:
        max_sessions = _env_int(source, "SPLICE_NPU_ANTI_SPIRAL_MAX_SESSIONS", DEFAULT_MAX_SESSIONS, min_val=1)
        raw_max_models = str(source.get("SPLICE_NPU_ANTI_SPIRAL_MAX_MODELS", "") or "").strip()
        max_models = (
            _env_int(source, "SPLICE_NPU_ANTI_SPIRAL_MAX_MODELS", max_sessions, min_val=1)
            if raw_max_models
            else max_sessions
        )
        ttl_s = _env_float(source, "SPLICE_NPU_ANTI_SPIRAL_TTL_S", DEFAULT_TTL_S, min_val=0.0, strict_min=True)
        mod_t = _env_float(
            source,
            "SPLICE_NPU_ANTI_SPIRAL_MODERATE_THRESHOLD",
            DEFAULT_MODERATE_THRESHOLD,
            min_val=0.0,
            max_val=1.0,
            strict_min=True,
        )
        high_t = _env_float(
            source,
            "SPLICE_NPU_ANTI_SPIRAL_HIGH_THRESHOLD",
            DEFAULT_HIGH_THRESHOLD,
            min_val=mod_t,
            max_val=1.0,
        )
        return cls(
            enabled=enabled,
            max_sessions=max_sessions,
            max_models=max_models,
            ttl_s=ttl_s,
            moderate_threshold=mod_t,
            high_threshold=high_t,
        )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> NpuAntiSpiralSampler | None:
        """Build from ``SPLICE_NPU_ANTI_SPIRAL*`` env vars when ``SPLICE_NPU_ANTI_SPIRAL`` is truthy."""
        source = os.environ if env is None else env
        if not _env_truthy(source, "SPLICE_NPU_ANTI_SPIRAL"):
            return None
        return cls._build_from_env(source, enabled=True)

    @classmethod
    def from_env_ondemand(cls, env: Mapping[str, str] | None = None) -> NpuAntiSpiralSampler:
        """Build an enabled sampler for per-request header activation even when env default is off."""
        source = os.environ if env is None else env
        return cls._build_from_env(source, enabled=True)

    def _evict_expired_locked(self, now: float) -> None:
        cutoff = now - self.ttl_s
        expired = [key for key, st in self._sessions.items() if st.last_spiral_at <= cutoff]
        for key in expired:
            del self._sessions[key]
        # _model_spirals is maintained in most-recent-write order so front eviction is O(expired).
        while self._model_spirals:
            oldest_key, oldest_dq = next(iter(self._model_spirals.items()))
            if not oldest_dq or oldest_dq[-1] <= cutoff:
                del self._model_spirals[oldest_key]
            else:
                break

    def _model_recent_count_locked(self, mkey: str, now: float) -> int:
        dq = self._model_spirals.get(mkey)
        if dq is None:
            return 0
        cutoff = now - self.ttl_s
        while dq and dq[0] <= cutoff:
            dq.popleft()
        if not dq:
            del self._model_spirals[mkey]
            return 0
        return len(dq)

    def record_spiral(
        self,
        body: Mapping[str, Any],
        *,
        model: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> int:
        """Record a watchdog-confirmed spiral for this session/model and return new session spiral count."""
        mkey = _model_key_for(body, model)
        s_hash = _session_root_hash(body, headers=headers)
        now = self._clock()
        with self._lock:
            self._evict_expired_locked(now)
            self._session_feedback_events += 1
            dq = self._model_spirals.get(mkey)
            if dq is None:
                dq = deque(maxlen=_MAX_MODEL_SPIRAL_EVENTS)
                self._model_spirals[mkey] = dq
            else:
                cutoff = now - self.ttl_s
                while dq and dq[0] <= cutoff:
                    dq.popleft()
                self._model_spirals.move_to_end(mkey)
            dq.append(now)
            while len(self._model_spirals) > self.max_models:
                self._model_spirals.popitem(last=False)
            if s_hash is None:
                return 0
            key = (mkey, s_hash)
            existing = self._sessions.get(key)
            if existing is not None:
                existing.spiral_count += 1
                existing.last_spiral_at = now
                self._sessions.move_to_end(key)
                return existing.spiral_count
            self._sessions[key] = _SessionSpiralState(spiral_count=1, last_spiral_at=now)
            self._sessions.move_to_end(key)
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)
            return 1

    def note_bypass(self) -> None:
        """Record an explicit per-request bypass via ``X-Splice-NPU-Anti-Spiral: 0``."""
        with self._lock:
            self._requests += 1
            self._bypassed += 1

    def score_prompt(
        self,
        body: Mapping[str, Any],
        *,
        model: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> AntiSpiralDecision:
        """Evaluate session spiral history + structural prompt risk without mutating ``body``."""
        mkey = _model_key_for(body, model)
        s_hash = _session_root_hash(body, headers=headers)
        now = self._clock()

        with self._lock:
            self._evict_expired_locked(now)
            session_spirals = 0
            if s_hash is not None:
                key = (mkey, s_hash)
                st = self._sessions.get(key)
                if st is not None:
                    self._sessions.move_to_end(key)
                    session_spirals = st.spiral_count
            model_recent = self._model_recent_count_locked(mkey, now)

        structural_score, indicators = _structural_risk_score(body)
        # Model-wide recent spirals add a small boost only when structural risk is already non-trivial,
        # preserving strict session isolation for clean prompts in other sessions.
        effective_structural = structural_score
        if model_recent > 0 and structural_score >= 0.45:
            effective_structural = min(1.0, round(structural_score + 0.10, 4))

        has_history = session_spirals >= 1
        has_structural = effective_structural >= self.moderate_threshold

        if has_history or effective_structural >= self.high_threshold:
            risk_tier = "high"
        elif has_structural:
            risk_tier = "moderate"
        else:
            risk_tier = "none"

        if has_history and has_structural:
            reason = "both"
        elif has_history:
            reason = "session_history"
        elif has_structural:
            reason = "structural"
        else:
            reason = "clean"

        pres, freq = _penalties_for_tier(risk_tier, session_spirals)
        return AntiSpiralDecision(
            risk_tier=risk_tier,
            reason=reason,
            applied=False,
            bypassed=False,
            greedy_bypassed=False,
            caller_preserved=False,
            structural_score=effective_structural,
            session_spirals=session_spirals,
            model_recent_spirals=model_recent,
            presence_penalty=pres,
            frequency_penalty=freq,
            indicators=indicators,
        )

    def apply_to_request(
        self,
        body: Mapping[str, Any],
        *,
        force: bool | None = None,
        model: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> tuple[Mapping[str, Any], AntiSpiralDecision]:
        """Score ``body`` and return ``(effective_body, AntiSpiralDecision)`` without mutating ``body``."""
        if force is False or (force is None and not self.enabled):
            with self._lock:
                self._requests += 1
                self._bypassed += 1
            return body, AntiSpiralDecision(
                risk_tier="none",
                reason="disabled",
                applied=False,
                bypassed=True,
                greedy_bypassed=False,
                caller_preserved=False,
                structural_score=0.0,
                session_spirals=0,
                model_recent_spirals=0,
            )

        # Absolute greedy-caller invariant: never alter deterministic sampling even when forced.
        if _is_greedy_sampling(body):
            with self._lock:
                self._requests += 1
                self._bypassed += 1
                self._greedy_bypassed += 1
            return body, AntiSpiralDecision(
                risk_tier="none",
                reason="greedy",
                applied=False,
                bypassed=True,
                greedy_bypassed=True,
                caller_preserved=False,
                structural_score=0.0,
                session_spirals=0,
                model_recent_spirals=0,
            )

        scored = self.score_prompt(body, model=model, headers=headers)
        if scored.risk_tier == "none":
            with self._lock:
                self._requests += 1
                self._tier_counts["none"] += 1
            return body, scored

        caller_has_pres = body.get("presence_penalty") is not None
        caller_has_freq = body.get("frequency_penalty") is not None
        caller_preserved = caller_has_pres or caller_has_freq

        injected_pres = None if caller_has_pres else scored.presence_penalty
        injected_freq = None if caller_has_freq else scored.frequency_penalty
        applied = (injected_pres is not None) or (injected_freq is not None)

        if applied:
            new_body = dict(body)
            if injected_pres is not None:
                new_body["presence_penalty"] = injected_pres
            if injected_freq is not None:
                new_body["frequency_penalty"] = injected_freq
            eff_body: Mapping[str, Any] = new_body
            final_reason = scored.reason
        else:
            eff_body = body
            final_reason = "caller_preserved"

        decision = AntiSpiralDecision(
            risk_tier=scored.risk_tier,
            reason=final_reason,
            applied=applied,
            bypassed=False,
            greedy_bypassed=False,
            caller_preserved=caller_preserved,
            structural_score=scored.structural_score,
            session_spirals=scored.session_spirals,
            model_recent_spirals=scored.model_recent_spirals,
            presence_penalty=injected_pres,
            frequency_penalty=injected_freq,
            indicators=scored.indicators,
        )

        with self._lock:
            self._requests += 1
            self._tier_counts[scored.risk_tier] = self._tier_counts.get(scored.risk_tier, 0) + 1
            if applied:
                self._nudged += 1
            if caller_preserved:
                self._caller_preserved += 1

        return eff_body, decision

    def stats(self) -> dict[str, Any]:
        """Return thread-safe runtime counters and configuration."""
        now = self._clock()
        with self._lock:
            self._evict_expired_locked(now)
            return {
                "enabled": self.enabled,
                "requests": self._requests,
                "nudged": self._nudged,
                "bypassed": self._bypassed,
                "greedy_bypassed": self._greedy_bypassed,
                "caller_preserved": self._caller_preserved,
                "session_feedback_events": self._session_feedback_events,
                "tracked_sessions": len(self._sessions),
                "tracked_models": len(self._model_spirals),
                "tier_counts": dict(self._tier_counts),
                "max_sessions": self.max_sessions,
                "max_models": self.max_models,
                "ttl_s": self.ttl_s,
            }

    def telemetry(self) -> dict[str, Any]:
        """Alias for ``stats()`` used by ``FleetMeshRouter.npu_status()``."""
        return self.stats()
