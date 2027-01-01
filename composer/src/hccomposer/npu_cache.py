"""Invention #7: Dual-Stage NPU Semantic Response Cache with Zero-False-Hit Invariant Gate.

Serves repeated and paraphrased queries directly from Hailo-10H NPU embeddings
(``siglip2`` or ``tinyclip`` via ``hailo-hub`` ``POST /v1/embeddings``) in
~15-25 ms with zero GPU tokens and zero GPU slots acquired, while preventing
semantic false hits via a two-stage verification pipeline:

- Eligibility gate: skips streaming requests, tool/function calls,
  ``cache_prompt=False``, ``temperature > 0.2``, ``n > 1``, multimodal parts,
  and multi-turn conversations (> 2 non-system messages).
- Stage 1 (NPU Semantic Embedding): embeds the normalized query on Hailo-10H
  (failing open on hub errors) and finds non-expired candidates with
  ``cosine >= sim_threshold`` inside the exact
  ``(endpoint_path, model_key, system_prompt_sha256, max_tokens_bucket)``
  partition.
- Stage 2 (Zero-False-Hit Invariant Gate, pure Python <0.05 ms): requires exact
  equality of numeric literals, code/technical identifiers & quoted spans, and
  negation polarity count before serving any cached response.
"""

from __future__ import annotations

import copy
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
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

import numpy as np

from hccomposer.npu_router import DEFAULT_EMBED_MODEL, normalize_embed_model

DEFAULT_HUB_URL = "http://127.0.0.1:8895"
DEFAULT_SIM_THRESHOLD = 0.92
DEFAULT_TTL_S = 300.0
DEFAULT_MAX_ENTRIES = 256
_MAX_EMBED_HTTP_BYTES = 16 * 1024 * 1024
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
_ELIGIBLE_ENDPOINTS = frozenset({"/v1/chat/completions", "/v1/completions"})
_SYSTEM_ROLES = frozenset({"system", "developer"})
_MAX_TEMPERATURE = 0.2
_MAX_NON_SYSTEM_MESSAGES = 2

# Linear-time Stage-2 invariant extractors (zero nested quantifiers).
_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_])-[0-9]+(?:\.[0-9]+)*"
    r"|(?<![A-Za-z0-9_])0[xX][0-9a-fA-F]+"
    r"|[0-9]+(?:\.[0-9]+)*"
)
_BACKTICK_RE = re.compile(r"`([^`\n]{1,200})`")
_DQUOTE_RE = re.compile(r'"([^"\n]{1,120})"')
_SQUOTE_RE = re.compile(r"(?<![A-Za-z0-9_])'([^'\n]{1,120})'(?![A-Za-z0-9_])")
_URL_RE = re.compile(r"https?://[^\s<>\"'`)}\]]+")
_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:\.{0,2}/[A-Za-z0-9._/-]+"
    r"|[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+){2,}"
    r"|[A-Za-z0-9_.-]+/[A-Za-z0-9_-]+\.[A-Za-z0-9]+)"
)
_DOTTED_SYMBOL_RE = re.compile(
    r"\b[A-Za-z_][A-Za-z0-9_-]*\.[A-Za-z_][A-Za-z0-9_-]+(?:\.[A-Za-z_][A-Za-z0-9_-]+)*\b"
)
_SHORT_EXT_FILE_RE = re.compile(r"\b[A-Za-z0-9_-]+\.(?:c|h|m|r|s)\b")
_HTTP_STATUS_RE = re.compile(r"\bHTTP\s+([1-5][0-9]{2})\b", re.IGNORECASE)
_CODE_ID_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,}(?:[-_][A-Z0-9]+)+\b")
_DASH_NUM_ID_RE = re.compile(r"\b[A-Za-z]+-[0-9]+[A-Za-z0-9-]*\b")
_SNAKE_CASE_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b")
_CAMEL_CASE_RE = re.compile(r"\b(?:[a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b")
_ALL_CAPS_RE = re.compile(r"\b[A-Z]{2,}[0-9]*\b")
_ALL_CAPS_STOPWORDS = frozenset(
    {
        "THE",
        "AND",
        "FOR",
        "ARE",
        "NOT",
        "YOU",
        "CAN",
        "HOW",
        "WHY",
        "WHO",
        "WHAT",
        "WHEN",
        "WHERE",
        "DOES",
        "IS",
        "IN",
        "TO",
        "OF",
        "ON",
        "IT",
        "OR",
        "AS",
        "AT",
        "BY",
        "BE",
        "IF",
        "DO",
        "NO",
        "SO",
        "UP",
        "MY",
        "WE",
        "HE",
        "ME",
        "US",
        "AN",
    }
)
_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|without|except|disabl(?:e|ed|es|ing)|false|off)\b"
    r"|[A-Za-z]+n['\u2019]t\b",
    re.IGNORECASE,
)

PartitionKey = tuple[str, str, str, str]
EmbedFn = Callable[[str, str], tuple[np.ndarray, float]]


@dataclass(frozen=True)
class InvariantSignature:
    """Deterministic Stage-2 fingerprint preventing semantic false hits."""

    numbers: tuple[str, ...]
    identifiers: frozenset[str]
    negation_count: int


@dataclass(frozen=True)
class PendingCacheContext:
    """Precomputed Stage-1/Stage-2 state passed from ``lookup`` to ``store``."""

    partition: PartitionKey
    query_hash: str
    embedding: np.ndarray
    invariant: InvariantSignature


@dataclass(frozen=True)
class CacheLookupResult:
    """Outcome of a dual-stage semantic cache lookup."""

    eligible: bool
    hit: bool
    response: dict[str, Any] | None = None
    similarity: float = 0.0
    embed_ms: float = 0.0
    age_s: float = 0.0
    reason: str = "miss"
    pending: PendingCacheContext | None = None


@dataclass
class _CacheEntry:
    partition: PartitionKey
    query_hash: str
    embedding: np.ndarray
    invariant: InvariantSignature
    response: dict[str, Any]
    created_mono: float
    expires_at: float


def extract_invariant_signature(text: str) -> InvariantSignature:
    """Extract numeric literals, technical identifiers/quoted spans, and negation polarity."""
    numbers = tuple(m.group(0).lower() for m in _NUM_RE.finditer(text))

    idents: set[str] = set()
    for m in _BACKTICK_RE.finditer(text):
        span = m.group(1).strip()
        if span:
            idents.add(f"`{span}`")
    for m in _DQUOTE_RE.finditer(text):
        span = m.group(1).strip()
        if span:
            idents.add(f'"{span}"')
    for m in _SQUOTE_RE.finditer(text):
        span = m.group(1).strip()
        if span:
            idents.add(f"'{span}'")
    for m in _URL_RE.finditer(text):
        url = m.group(0).rstrip(".,;:!?")
        if url:
            idents.add(url)
    for m in _PATH_RE.finditer(text):
        path = m.group(0).rstrip(".,;:!?")
        if path:
            idents.add(path)
    for m in _DOTTED_SYMBOL_RE.finditer(text):
        idents.add(m.group(0))
    for m in _SHORT_EXT_FILE_RE.finditer(text):
        idents.add(m.group(0))
    for m in _HTTP_STATUS_RE.finditer(text):
        idents.add(f"http:{m.group(1)}")
    for m in _CODE_ID_RE.finditer(text):
        idents.add(m.group(0))
    for m in _DASH_NUM_ID_RE.finditer(text):
        idents.add(m.group(0))
    for m in _SNAKE_CASE_RE.finditer(text):
        idents.add(m.group(0))
    for m in _CAMEL_CASE_RE.finditer(text):
        idents.add(m.group(0))
    for m in _ALL_CAPS_RE.finditer(text):
        tok = m.group(0)
        if tok not in _ALL_CAPS_STOPWORDS:
            idents.add(tok)

    neg_count = sum(1 for _ in _NEGATION_RE.finditer(text))
    return InvariantSignature(
        numbers=numbers,
        identifiers=frozenset(idents),
        negation_count=neg_count,
    )


def _max_tokens_bucket(body: Mapping[str, Any]) -> str:
    raw = body.get("max_tokens")
    if raw is None:
        raw = body.get("max_completion_tokens")
    if raw is None:
        return "default"
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return "invalid"
    val = float(raw)
    if not math.isfinite(val) or val <= 0:
        return "invalid"
    if val <= 64:
        return "<=64"
    if val <= 256:
        return "<=256"
    if val <= 1024:
        return "<=1024"
    if val <= 4096:
        return "<=4096"
    return ">4096"


def _extract_message_text(content: Any) -> tuple[str | None, str | None]:
    """Return ``(text, bypass_reason)`` for a single chat message content field."""
    if isinstance(content, str):
        return content, None
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if not isinstance(part, Mapping) or part.get("type") != "text":
                return None, "multimodal"
            txt = part.get("text")
            if not isinstance(txt, str):
                return None, "multimodal"
            parts.append(txt)
        return " ".join(parts), None
    return None, "invalid_content"


def _extract_eligible_request(
    body: Mapping[str, Any],
    endpoint_path: str,
) -> tuple[PartitionKey | None, str, str | None]:
    """Validate cache eligibility and return ``(partition_key, query_text, bypass_reason)``."""
    if endpoint_path not in _ELIGIBLE_ENDPOINTS:
        return None, "", "unsupported_endpoint"
    if body.get("stream"):
        return None, "", "streaming"
    if body.get("cache_prompt") is False:
        return None, "", "cache_prompt_false"
    if body.get("tools") or body.get("functions"):
        return None, "", "tools"

    temp = body.get("temperature")
    if temp is not None:
        if isinstance(temp, bool) or not isinstance(temp, (int, float)):
            return None, "", "temperature"
        ft = float(temp)
        if not math.isfinite(ft) or ft > _MAX_TEMPERATURE:
            return None, "", "temperature"

    n_val = body.get("n")
    if n_val is not None:
        if isinstance(n_val, bool) or not isinstance(n_val, (int, float)):
            return None, "", "multi_n"
        fn = float(n_val)
        if not math.isfinite(fn) or fn > 1:
            return None, "", "multi_n"

    system_text = ""
    user_text = ""
    if endpoint_path == "/v1/completions":
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return None, "", "invalid_prompt"
        user_text = prompt.strip()
    else:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return None, "", "invalid_messages"
        sys_parts: list[str] = []
        non_sys: list[tuple[str, str]] = []
        for msg in messages:
            if not isinstance(msg, Mapping):
                return None, "", "invalid_messages"
            role = str(msg.get("role") or "").strip().lower()
            if role in ("tool", "function"):
                return None, "", "tools"
            txt, err = _extract_message_text(msg.get("content"))
            if err is not None or txt is None:
                return None, "", err or "invalid_content"
            if role in _SYSTEM_ROLES:
                sys_parts.append(txt.strip())
            else:
                non_sys.append((role, txt.strip()))
        if not non_sys or len(non_sys) > _MAX_NON_SYSTEM_MESSAGES:
            return None, "", "multi_turn"
        if non_sys[-1][0] != "user":
            return None, "", "non_user_tail"
        system_text = "\n".join(p for p in sys_parts if p)
        user_text = non_sys[0][1] if len(non_sys) == 1 else "\n".join(f"{r}: {t}" for r, t in non_sys if t)
        if not user_text.strip():
            return None, "", "empty_query"

    rf = body.get("response_format")
    sys_hash_input = system_text
    if rf is not None:
        try:
            sys_hash_input = f"{system_text}\x00rf:{json.dumps(rf, sort_keys=True)}"
        except (TypeError, ValueError):
            return None, "", "response_format"

    model_key = str(body.get("model") or "").strip()
    sys_sha = sha256(sys_hash_input.encode("utf-8", errors="surrogatepass")).hexdigest()
    mt_bucket = _max_tokens_bucket(body)
    if mt_bucket == "invalid":
        return None, "", "invalid_max_tokens"

    partition: PartitionKey = (endpoint_path, model_key, sys_sha, mt_bucket)
    return partition, user_text, None


def _is_cacheable_response(response: Mapping[str, Any], endpoint_path: str) -> bool:
    if not isinstance(response, Mapping) or response.get("error") is not None:
        return False
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        return False
    c0 = choices[0]
    if endpoint_path == "/v1/completions":
        txt = c0.get("text")
        return isinstance(txt, str) and bool(txt.strip())
    msg = c0.get("message")
    if not isinstance(msg, Mapping):
        return False
    if msg.get("tool_calls") or msg.get("function_call"):
        return False
    content = msg.get("content")
    return isinstance(content, str) and bool(content.strip())


def _l2_unit(vec: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(vec, dtype=np.float32).ravel()
    if arr.size == 0 or not np.isfinite(arr).all():
        return None
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-12:
        return None
    unit = (arr / norm).astype(np.float32, copy=False)
    unit.setflags(write=False)
    return unit


def _env_float_raw(env: Mapping[str, str], key: str, default: float) -> float:
    raw = str(env.get(key, "") or "").strip()
    if not raw:
        return default
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"{key} must be finite, got {raw!r}")
    return val


def _env_int_raw(env: Mapping[str, str], key: str, default: int, *, min_val: int = 1) -> int:
    raw = str(env.get(key, "") or "").strip()
    if not raw:
        return default
    val = int(raw)
    if val < min_val:
        raise ValueError(f"{key} must be >= {min_val}, got {val}")
    return val


class NpuSemanticResponseCache:
    """Thread-safe bounded LRU dual-stage semantic response cache backed by Hailo-10H."""

    def __init__(
        self,
        *,
        hub_http_url: str = DEFAULT_HUB_URL,
        embed_model: str = DEFAULT_EMBED_MODEL,
        sim_threshold: float = DEFAULT_SIM_THRESHOLD,
        ttl_s: float = DEFAULT_TTL_S,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        timeout_s: float = 2.0,
        enabled: bool = True,
        clock: Callable[[], float] = time.monotonic,
        embed_fn: EmbedFn | None = None,
    ) -> None:
        clean_url = str(hub_http_url or "").strip().rstrip("/")
        if clean_url and not clean_url.startswith(("http://", "https://")):
            raise ValueError(f"hub_http_url must start with http:// or https://, got {hub_http_url!r}")
        if isinstance(sim_threshold, bool) or not isinstance(sim_threshold, (int, float)):
            raise ValueError(f"sim_threshold must be a finite float, got {sim_threshold!r}")
        thresh = float(sim_threshold)
        if not math.isfinite(thresh) or not 0.0 <= thresh <= 1.0:
            raise ValueError(f"sim_threshold must be in [0.0, 1.0], got {sim_threshold!r}")
        if isinstance(ttl_s, bool) or not isinstance(ttl_s, (int, float)) or not math.isfinite(ttl_s) or ttl_s <= 0.0:
            raise ValueError(f"ttl_s must be finite and > 0, got {ttl_s!r}")
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError(f"max_entries must be a positive integer, got {max_entries!r}")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0.0
        ):
            raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s!r}")

        self.hub_http_url = clean_url
        self.embed_model = normalize_embed_model(embed_model)
        self.sim_threshold = thresh
        self.ttl_s = float(ttl_s)
        self.max_entries = int(max_entries)
        self.timeout_s = float(timeout_s)
        self.enabled = bool(enabled)
        self._clock = clock
        self._embed_fn = embed_fn

        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[PartitionKey, str], _CacheEntry] = OrderedDict()
        self._lookups = 0
        self._hits = 0
        self._misses = 0
        self._bypasses = 0
        self._invariant_rejects = 0
        self._stores = 0
        self._evictions = 0
        self._expirations = 0
        self._hub_errors = 0
        self._embed_ms_total = 0.0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> NpuSemanticResponseCache | None:
        """Build from ``SPLICE_NPU_CACHE*`` env vars when ``SPLICE_NPU_CACHE`` is truthy."""
        source = os.environ if env is None else env
        flag = str(source.get("SPLICE_NPU_CACHE", "") or "").strip().lower()
        if flag not in _TRUTHY_ENV:
            return None
        hub_url = str(source.get("SPLICE_NPU_HUB_URL", "") or "").strip() or DEFAULT_HUB_URL
        embed_model = normalize_embed_model(source.get("SPLICE_NPU_EMBED_MODEL"))
        raw_thresh = _env_float_raw(source, "SPLICE_NPU_CACHE_THRESHOLD", DEFAULT_SIM_THRESHOLD)
        sim_threshold = max(0.5, min(1.0, raw_thresh))
        ttl_s = _env_float_raw(source, "SPLICE_NPU_CACHE_TTL_S", DEFAULT_TTL_S)
        if ttl_s <= 0.0:
            raise ValueError(f"SPLICE_NPU_CACHE_TTL_S must be > 0, got {ttl_s}")
        max_entries = _env_int_raw(source, "SPLICE_NPU_CACHE_MAX_ENTRIES", DEFAULT_MAX_ENTRIES, min_val=1)
        return cls(
            hub_http_url=hub_url,
            embed_model=embed_model,
            sim_threshold=sim_threshold,
            ttl_s=ttl_s,
            max_entries=max_entries,
            enabled=True,
        )

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def note_bypass(self) -> None:
        with self._lock:
            self._bypasses += 1

    def _embed_text(self, text: str) -> tuple[np.ndarray | None, float]:
        if self._embed_fn is not None:
            try:
                vec, ms = self._embed_fn(text, self.embed_model)
                unit = _l2_unit(vec)
                if unit is None:
                    return None, 0.0
                ms_f = float(ms) if math.isfinite(float(ms)) and float(ms) >= 0.0 else 0.0
                return unit, ms_f
            except Exception:
                return None, 0.0

        if not self.hub_http_url:
            return None, 0.0
        payload = json.dumps({"model": self.embed_model, "input": text}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.hub_http_url}/v1/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read(_MAX_EMBED_HTTP_BYTES + 1)
            if len(raw) > _MAX_EMBED_HTTP_BYTES:
                return None, 0.0
            doc = json.loads(raw.decode("utf-8"))
        except (OSError, ValueError, TypeError, RecursionError, urllib.error.URLError, http.client.HTTPException):
            return None, 0.0
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if not isinstance(doc, Mapping):
            return None, 0.0
        data = doc.get("data")
        if not isinstance(data, list) or not data or not isinstance(data[0], Mapping):
            return None, 0.0
        raw_emb = data[0].get("embedding")
        if not isinstance(raw_emb, list) or not raw_emb:
            return None, 0.0
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw_emb):
            return None, 0.0
        try:
            arr = np.asarray(raw_emb, dtype=np.float32)
        except (TypeError, ValueError, OverflowError):
            return None, 0.0
        unit = _l2_unit(arr)
        if unit is None:
            return None, 0.0
        raw_ms = doc.get("infer_ms", wall_ms)
        embed_ms = wall_ms
        if isinstance(raw_ms, (int, float)) and not isinstance(raw_ms, bool):
            try:
                cand_ms = float(raw_ms)
                if math.isfinite(cand_ms) and cand_ms >= 0.0:
                    embed_ms = cand_ms
            except (TypeError, ValueError, OverflowError):
                embed_ms = wall_ms
        return unit, embed_ms

    def _purge_expired_locked(self, now: float) -> None:
        expired = [k for k, entry in self._entries.items() if entry.expires_at <= now]
        for k in expired:
            del self._entries[k]
            self._expirations += 1

    def lookup(
        self,
        body: Mapping[str, Any],
        *,
        endpoint_path: str = "/v1/chat/completions",
    ) -> CacheLookupResult:
        """Run eligibility check, Stage-1 NPU semantic search, and Stage-2 invariant verification."""
        if not self.enabled:
            return CacheLookupResult(eligible=False, hit=False, reason="disabled")

        partition, user_text, bypass_reason = _extract_eligible_request(body, endpoint_path)
        if partition is None or bypass_reason is not None:
            with self._lock:
                self._bypasses += 1
            return CacheLookupResult(eligible=False, hit=False, reason=bypass_reason or "bypass")

        normalized_query = " ".join(user_text.split())
        query_hash = sha256(normalized_query.encode("utf-8", errors="surrogatepass")).hexdigest()
        invariant = extract_invariant_signature(user_text)

        # Stage 1: NPU embedding OUTSIDE the lock so concurrent requests never serialize on HTTP I/O.
        query_vec, embed_ms = self._embed_text(normalized_query)
        if query_vec is None:
            with self._lock:
                self._lookups += 1
                self._misses += 1
                self._hub_errors += 1
            return CacheLookupResult(eligible=True, hit=False, reason="hub_error")

        pending = PendingCacheContext(
            partition=partition,
            query_hash=query_hash,
            embedding=query_vec,
            invariant=invariant,
        )

        now = self._clock()
        best_match: tuple[float, tuple[PartitionKey, str], dict[str, Any], float] | None = None
        rejected_any = False

        with self._lock:
            self._lookups += 1
            self._embed_ms_total += embed_ms
            self._purge_expired_locked(now)

            # Collect partition candidates with cosine >= sim_threshold, highest similarity first.
            candidates: list[tuple[float, tuple[PartitionKey, str], _CacheEntry]] = []
            for key, entry in self._entries.items():
                if entry.partition != partition:
                    continue
                if entry.embedding.shape != query_vec.shape:
                    continue
                sim = float(np.dot(query_vec, entry.embedding))
                if sim >= self.sim_threshold:
                    candidates.append((sim, key, entry))

            if candidates:
                candidates.sort(key=lambda item: item[0], reverse=True)
                for sim, key, entry in candidates:
                    # Stage 2: strict zero-false-hit invariant gate.
                    if entry.invariant == invariant:
                        self._entries.move_to_end(key)
                        self._hits += 1
                        age_s = max(0.0, now - entry.created_mono)
                        best_match = (min(1.0, sim), key, entry.response, age_s)
                        break
                    rejected_any = True

            if best_match is None:
                self._misses += 1
                if rejected_any:
                    self._invariant_rejects += 1

        if best_match is None:
            return CacheLookupResult(
                eligible=True,
                hit=False,
                embed_ms=embed_ms,
                reason="invariant_reject" if rejected_any else "miss",
                pending=pending,
            )

        sim, _key, stored_resp, age_s = best_match
        # stored_resp is never mutated after store(), so deepcopy outside lock is thread-safe.
        reply = copy.deepcopy(stored_resp)
        reply["created"] = int(time.time())
        reply["splice_mesh"] = {
            "mode": "fleet-mesh",
            "spec_decode_active": False,
            "npu_cache": {
                "hit": True,
                "similarity": round(sim, 5),
                "embed_ms": round(embed_ms, 3),
                "embed_model": self.embed_model,
                "age_s": round(age_s, 3),
            },
        }
        return CacheLookupResult(
            eligible=True,
            hit=True,
            response=reply,
            similarity=sim,
            embed_ms=embed_ms,
            age_s=age_s,
            reason="hit",
        )

    def store(
        self,
        pending: PendingCacheContext,
        response: Mapping[str, Any],
    ) -> bool:
        """Store a verified clean GPU response using precomputed Stage-1/Stage-2 context."""
        if not self.enabled or not _is_cacheable_response(response, pending.partition[0]):
            return False

        clean_copy = copy.deepcopy(dict(response))
        clean_copy.pop("splice_mesh", None)
        now = self._clock()
        entry_key = (pending.partition, pending.query_hash)
        entry = _CacheEntry(
            partition=pending.partition,
            query_hash=pending.query_hash,
            embedding=pending.embedding,
            invariant=pending.invariant,
            response=clean_copy,
            created_mono=now,
            expires_at=now + self.ttl_s,
        )
        with self._lock:
            self._purge_expired_locked(now)
            self._entries[entry_key] = entry
            self._entries.move_to_end(entry_key)
            self._stores += 1
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
                self._evictions += 1
        return True

    def store_request_response(
        self,
        body: Mapping[str, Any],
        response: Mapping[str, Any],
        *,
        endpoint_path: str = "/v1/chat/completions",
    ) -> bool:
        """Convenience helper to embed and store a request/response pair directly."""
        if not self.enabled:
            return False
        partition, user_text, bypass_reason = _extract_eligible_request(body, endpoint_path)
        if partition is None or bypass_reason is not None:
            return False
        if not _is_cacheable_response(response, endpoint_path):
            return False
        normalized_query = " ".join(user_text.split())
        query_vec, _embed_ms = self._embed_text(normalized_query)
        if query_vec is None:
            return False
        pending = PendingCacheContext(
            partition=partition,
            query_hash=sha256(normalized_query.encode("utf-8", errors="surrogatepass")).hexdigest(),
            embedding=query_vec,
            invariant=extract_invariant_signature(user_text),
        )
        return self.store(pending, response)

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "hub_http_url": self.hub_http_url,
                "embed_model": self.embed_model,
                "sim_threshold": self.sim_threshold,
                "ttl_s": self.ttl_s,
                "max_entries": self.max_entries,
                "entries": len(self._entries),
                "lookups": self._lookups,
                "hits": self._hits,
                "misses": self._misses,
                "bypasses": self._bypasses,
                "invariant_rejects": self._invariant_rejects,
                "stores": self._stores,
                "evictions": self._evictions,
                "expirations": self._expirations,
                "hub_errors": self._hub_errors,
                "hit_rate": round(self._hits / self._lookups, 4) if self._lookups else None,
                "embed_ms_total": round(self._embed_ms_total, 3),
            }
