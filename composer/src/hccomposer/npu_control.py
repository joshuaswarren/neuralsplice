"""Unified stdlib + NumPy Hailo-10H NPU control plane for Inventions #1, #2, and #5.

Speaks the 7-byte Unix-socket binary IPC protocol (``<BHI`` request / ``<BII``
response, ``CMD_INFER=1``) directly to ``hailo-hub`` via
:class:`hccomposer.npu_router.HailoHubSocketClient`, with zero cross-lane
imports and deterministic fail-open CPU fallbacks when the hub is absent or
times out:

- Invention #1 (:class:`NpuSparseKvCompactor`, slot ``coda_kv_scorer``):
  Batch-64 ``[1, 64, 1, 32]`` sparse-KV page importance scoring and prompt
  compaction preserving sink opening pages, recent tail pages, and top
  query-matching middle pages.
- Invention #2 (:class:`NpuTreePrunerClient`, slot ``draft_tree_pruner``):
  Batch-64 ``[1, 64, 1, 64]`` strictly prefix-causal draft-tree scoring with
  parent-closure preservation via :func:`hccomposer.hybrid_drafter.prune_draft_tree`.
- Invention #5 (:class:`NpuStreamWatchdog`, slot ``tier2_temporal_arbiter``):
  Causal 8-frame ``[1, 1, 8, 64]`` mid-stream degeneration watchdog with
  strict 0-ULP greedy safety guard (``temperature == 0`` zero-overhead
  pass-through) and bounded single-retry recovery.
"""

from __future__ import annotations

import math
import os
import re
import threading
import time
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from hccomposer.hybrid_drafter import prune_draft_tree
from hccomposer.npu_router import HailoHubSocketClient, HailoHubSocketError

DEFAULT_HAILO_HUB_SOCK = "/tmp/hailo-hub.sock"
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})

# Invention #1 (coda_kv_scorer.hef): [1, 64, 1, 32] -> [1, 64, 1, 1]
CODA_KV_SLOT = "coda_kv_scorer"
CODA_KV_PAGES = 64
CODA_KV_FEAT_DIM = 32
_CODA_MAX_CONTEXT = 262144.0

# Invention #2 (draft_tree_pruner.hef): [1, 64, 1, 64] -> [1, 64, 1, 1]
TREE_PRUNER_SLOT = "draft_tree_pruner"
TREE_MAX_BRANCHES = 64
TREE_FEAT_DIM = 64
TREE_PRUNER_SOURCES: tuple[str, ...] = ("ngram", "mtp", "dflash2", "convcache")
_TREE_SOURCE_INDEX = {name: i for i, name in enumerate(TREE_PRUNER_SOURCES)}

# Invention #5 (tier2_temporal_arbiter.hef): [1, 1, 8, 64] -> [1, 1, 1, 16]
ARBITER_SLOT = "tier2_temporal_arbiter"
ARBITER_FRAMES = 8
ARBITER_FEAT_DIM = 64
ARBITER_OUT_DIM = 16
ARBITER_BASE_DIM = 8

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")


def _env_truthy(env: Mapping[str, str], key: str) -> bool:
    return str(env.get(key, "") or "").strip().lower() in _TRUTHY_ENV


def _env_int(env: Mapping[str, str], key: str, default: int, *, min_val: int = 0) -> int:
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
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    raw = str(env.get(key, "") or "").strip()
    if not raw:
        return default
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"{key} must be finite, got {raw!r}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{key} must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{key} must be <= {max_val}, got {val}")
    return val


def _check_finite(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a finite float, got {val!r}") from None
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return f


def _sigmoid(x: float) -> float:
    clamped = max(-40.0, min(40.0, float(x)))
    return 1.0 / (1.0 + math.exp(-clamped))


def _stable_hash(token: str) -> int:
    # Deterministic FNV-1a 32-bit hash so bucket projections are process-invariant.
    h = 2166136261
    for b in token.encode("utf-8", errors="ignore"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


# ------------------------------------------------ Invention #1: Sparse KV --


def split_text_pages(text: str, *, target_chars: int = 384, max_pages: int = 256) -> list[str]:
    """Split a long prompt into bounded paragraph/chunk pages (~256-512 chars, <= max_pages)."""
    if not text:
        return []
    eff_target = max(128, int(target_chars))
    if len(text) > eff_target * max_pages:
        eff_target = math.ceil(len(text) / max_pages)

    raw_blocks = [blk for blk in re.split(r"\n{2,}", text) if blk]
    pages: list[str] = []
    buf: list[str] = []
    buf_len = 0

    def _flush() -> None:
        nonlocal buf_len
        if buf:
            pages.append("\n\n".join(buf))
            buf.clear()
            buf_len = 0

    for blk in raw_blocks:
        if len(blk) > int(eff_target * 1.5):
            _flush()
            start = 0
            while start < len(blk):
                end = min(len(blk), start + eff_target)
                if end < len(blk):
                    split_at = blk.rfind("\n", start + eff_target // 2, end)
                    if split_at == -1:
                        split_at = blk.rfind(" ", start + eff_target // 2, end)
                    if split_at > start:
                        end = split_at
                pages.append(blk[start:end].strip() or blk[start:end])
                start = end
                while start < len(blk) and blk[start] in " \t\n":
                    start += 1
        elif buf and buf_len + len(blk) + 2 > eff_target:
            _flush()
            buf.append(blk)
            buf_len = len(blk)
        else:
            buf.append(blk)
            buf_len += len(blk) + (2 if len(buf) > 1 else 0)
    _flush()

    while len(pages) > max_pages:
        merged: list[str] = []
        for i in range(0, len(pages), 2):
            if i + 1 < len(pages):
                merged.append(pages[i] + "\n\n" + pages[i + 1])
            else:
                merged.append(pages[i])
        pages = merged
    return pages


def featurize_text_pages(
    pages: Sequence[str],
    query: str,
    *,
    sink_pages: int = 2,
    recent_pages: int = 4,
    context_tokens: int = 32768,
) -> np.ndarray:
    """Build ``(N_pages, 32)`` float32 features aligned with ``coda_kv_scorer.hef``."""
    n_pages = len(pages)
    if n_pages == 0:
        return np.zeros((0, CODA_KV_FEAT_DIM), dtype=np.float32)

    page_tokens: list[list[str]] = [[m.group(0).lower() for m in _WORD_RE.finditer(p)] for p in pages]
    query_tokens = [m.group(0).lower() for m in _WORD_RE.finditer(query)]
    if not query_tokens and page_tokens[-1]:
        query_tokens = page_tokens[-1][-64:]

    df: Counter[str] = Counter()
    for toks in page_tokens:
        df.update(set(toks))

    def _idf(tok: str) -> float:
        return math.log((n_pages + 1.0) / (df.get(tok, 0) + 1.0)) + 1.0

    q_counts = Counter(query_tokens)
    q_weights = {t: (1.0 + math.log(c)) * _idf(t) for t, c in q_counts.items()}
    q_norm = math.sqrt(sum(w * w for w in q_weights.values())) + 1e-6
    q_buckets = np.zeros(16, dtype=np.float32)
    for t, w in q_weights.items():
        q_buckets[_stable_hash(t) & 15] += float(w)
    q_bucket_norm = float(np.linalg.norm(q_buckets)) + 1e-6
    q_unique = set(q_weights)
    rare_query = {t for t in q_unique if len(t) >= 5 and df.get(t, 0) <= max(2, n_pages // 5)}

    feats = np.zeros((n_pages, CODA_KV_FEAT_DIM), dtype=np.float32)
    norms = np.zeros(n_pages, dtype=np.float32)
    denom = float(max(n_pages - 1, 1))
    ctx_scale = float(np.clip(math.log2(max(context_tokens, 1024) / 1024.0) / 8.0, 0.0, 1.5))

    for i, toks in enumerate(page_tokens):
        counts = Counter(toks)
        total = max(1, len(toks))
        p_weights = {t: (1.0 + math.log(c)) * _idf(t) for t, c in counts.items()}
        p_norm = math.sqrt(sum(w * w for w in p_weights.values())) + 1e-6
        norms[i] = float(p_norm)

        p_buckets = np.zeros(16, dtype=np.float32)
        for t, w in p_weights.items():
            p_buckets[_stable_hash(t) & 15] += float(w)
        # [0..15]: 16 bucketed positive query-page TF-IDF projections.
        feats[i, 0:16] = np.clip((p_buckets * q_buckets) / (q_bucket_norm * max(1.0, p_norm / 4.0)), 0.0, 8.0)

        dot = 0.0
        max_hit = 0.0
        matched = 0
        rare_hits = 0
        for t, qw in q_weights.items():
            pw = p_weights.get(t)
            if pw is not None:
                prod = pw * qw
                dot += prod
                if prod > max_hit:
                    max_hit = prod
                matched += 1
                if t in rare_query:
                    rare_hits += 1

        cosine = dot / (p_norm * q_norm) if q_weights else 0.0
        mean_overlap = dot / max(1.0, q_norm * math.sqrt(max(1, len(q_weights))))
        # Shannon entropy over page token distribution, scaled to [0, 4].
        entropy = 0.0
        if counts:
            for c in counts.values():
                p = c / total
                entropy -= p * math.log2(p)

        feats[i, 16] = float(np.clip(mean_overlap, 0.0, 8.0))
        feats[i, 17] = float(np.clip(max_hit / q_norm, 0.0, 8.0))
        feats[i, 18] = 0.0
        feats[i, 19] = float(np.clip(cosine, -1.0, 1.0))
        feats[i, 20] = float(np.clip(math.log1p(p_norm), 0.0, 8.0))
        feats[i, 21] = float(matched / max(1, len(q_unique)))
        feats[i, 22] = float(np.clip(len(counts) / total, 0.0, 4.0))
        feats[i, 23] = float(np.clip(entropy / 3.0, 0.0, 4.0))
        feats[i, 24] = float(i / denom)
        feats[i, 25] = float(math.log1p((n_pages - 1) - i) / math.log1p(_CODA_MAX_CONTEXT))
        feats[i, 26] = 1.0 if i < sink_pages else 0.0
        feats[i, 27] = 1.0 if i >= max(0, n_pages - recent_pages) else 0.0
        feats[i, 28] = ctx_scale
        feats[i, 29] = float(min(1.0, rare_hits / max(1, len(rare_query)))) if rare_query else 0.0
        feats[i, 31] = 1.0

    feats[:, 30] = np.argsort(np.argsort(norms)).astype(np.float32) / denom
    return feats


def cpu_score_kv_features(page_features: np.ndarray) -> np.ndarray:
    """Deterministic CPU reference matching ``coda_kv_scorer`` feature weights."""
    feats = np.asarray(page_features, dtype=np.float32)
    if feats.ndim != 2 or feats.shape[1] != CODA_KV_FEAT_DIM or len(feats) == 0:
        raise ValueError(f"page_features must have shape (N, {CODA_KV_FEAT_DIM}) with N > 0, got {feats.shape}")
    if not np.isfinite(feats).all():
        raise ValueError("page_features must be finite")
    return (
        0.55 * feats[:, 16]
        + 0.35 * feats[:, 17]
        + 0.25 * feats[:, 19]
        + 0.60 * feats[:, 26]
        + 0.45 * feats[:, 27]
        + 0.30 * feats[:, 29]
        - 0.20 * feats[:, 25]
        + 0.10 * feats[:, 0:16].mean(axis=1)
    ).astype(np.float32)


def _find_longest_text_block(body: Mapping[str, Any]) -> tuple[str | None, Any, str]:
    """Locate the longest text block in ``body`` without mutating it.

    Returns ``(kind, locator, text)`` where ``kind`` is ``"prompt"``,
    ``"message_str"`` (locator = msg_idx), ``"message_part"`` (locator =
    (msg_idx, part_idx)), or ``None`` if no text was found.
    """
    best_kind: str | None = None
    best_loc: Any = None
    best_text = ""

    prompt = body.get("prompt")
    if isinstance(prompt, str) and len(prompt) > len(best_text):
        best_kind, best_loc, best_text = "prompt", None, prompt

    messages = body.get("messages")
    if isinstance(messages, list):
        for msg_idx, msg in enumerate(messages):
            if not isinstance(msg, Mapping):
                continue
            content = msg.get("content")
            if isinstance(content, str) and len(content) > len(best_text):
                best_kind, best_loc, best_text = "message_str", msg_idx, content
            elif isinstance(content, list):
                for part_idx, part in enumerate(content):
                    if isinstance(part, Mapping) and part.get("type") == "text":
                        txt = part.get("text")
                        if isinstance(txt, str) and len(txt) > len(best_text):
                            best_kind, best_loc, best_text = "message_part", (msg_idx, part_idx), txt
    return best_kind, best_loc, best_text


def _extract_query_text(body: Mapping[str, Any], fallback_text: str) -> str:
    messages = body.get("messages")
    if isinstance(messages, list):
        for msg in reversed(messages):
            if not isinstance(msg, Mapping) or msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                return content[-512:]
            if isinstance(content, list):
                parts = [
                    p["text"]
                    for p in content
                    if isinstance(p, Mapping) and p.get("type") == "text" and isinstance(p.get("text"), str)
                ]
                joined = " ".join(parts).strip()
                if joined:
                    return joined[-512:]
    return fallback_text[-512:]


def _replace_text_block(body: Mapping[str, Any], kind: str, locator: Any, new_text: str) -> dict[str, Any]:
    updated = dict(body)
    if kind == "prompt":
        updated["prompt"] = new_text
        return updated
    messages = list(body["messages"])
    if kind == "message_str":
        msg = dict(messages[locator])
        msg["content"] = new_text
        messages[locator] = msg
    elif kind == "message_part":
        msg_idx, part_idx = locator
        msg = dict(messages[msg_idx])
        parts = list(msg["content"])
        part = dict(parts[part_idx])
        part["text"] = new_text
        parts[part_idx] = part
        msg["content"] = parts
        messages[msg_idx] = msg
    updated["messages"] = messages
    return updated


def _rebuild_compacted_text(pages: Sequence[str], keep_mask: Sequence[bool]) -> str:
    out: list[str] = []
    skipped = 0
    for page, keep in zip(pages, keep_mask, strict=True):
        if keep:
            if skipped > 0:
                out.append(f"[... {skipped} cold pages evicted by NPU sparse-KV ...]")
                skipped = 0
            out.append(page)
        else:
            skipped += 1
    if skipped > 0:
        out.append(f"[... {skipped} cold pages evicted by NPU sparse-KV ...]")
    return "\n\n".join(out)


class NpuSparseKvCompactor:
    """Invention #1: Hailo-10H ``coda_kv_scorer`` sparse-KV eviction and prompt compactor."""

    def __init__(
        self,
        *,
        hub_sock: str = DEFAULT_HAILO_HUB_SOCK,
        slot: str = CODA_KV_SLOT,
        enabled: bool = True,
        min_chars: int = 16000,
        keep_ratio: float = 0.35,
        sink_pages: int = 2,
        recent_pages: int = 4,
        max_pages: int = 256,
        timeout_s: float = 2.0,
    ) -> None:
        if not math.isfinite(keep_ratio) or not 0.0 < keep_ratio <= 1.0:
            raise ValueError(f"keep_ratio must be in (0, 1], got {keep_ratio!r}")
        if sink_pages < 0 or recent_pages < 0 or min_chars < 0 or max_pages < 1:
            raise ValueError("sink_pages, recent_pages, min_chars must be >= 0 and max_pages >= 1")
        self.hub_sock = hub_sock
        self.slot = slot
        self.enabled = bool(enabled)
        self.min_chars = int(min_chars)
        self.keep_ratio = float(keep_ratio)
        self.sink_pages = int(sink_pages)
        self.recent_pages = int(recent_pages)
        self.max_pages = int(max_pages)
        self._client = HailoHubSocketClient(hub_sock, timeout_s=timeout_s)
        self._lock = threading.Lock()
        self._requests = 0
        self._compacted_requests = 0
        self._bypassed_requests = 0
        self._npu_calls = 0
        self._cpu_fallbacks = 0
        self._pages_evicted_total = 0
        self._chars_saved_total = 0
        self._npu_ms_total = 0.0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> NpuSparseKvCompactor | None:
        source = os.environ if env is None else env
        if not _env_truthy(source, "SPLICE_NPU_KV_EVICT"):
            return None
        return cls(
            hub_sock=str(source.get("SPLICE_HAILO_HUB_SOCK", "") or "").strip() or DEFAULT_HAILO_HUB_SOCK,
            min_chars=_env_int(source, "SPLICE_NPU_KV_EVICT_MIN_CHARS", 16000, min_val=0),
            keep_ratio=_env_float(source, "SPLICE_NPU_KV_EVICT_KEEP_RATIO", 0.35, min_val=0.01, max_val=1.0),
            sink_pages=_env_int(source, "SPLICE_NPU_KV_EVICT_SINK_PAGES", 2, min_val=0),
            recent_pages=_env_int(source, "SPLICE_NPU_KV_EVICT_RECENT_PAGES", 4, min_val=0),
        )

    def _score_batches(self, feats: np.ndarray) -> tuple[np.ndarray, int, str]:
        n_pages = len(feats)
        if self.hub_sock and os.path.exists(self.hub_sock):
            try:
                out = np.empty(n_pages, dtype=np.float32)
                total_us = 0
                buf = np.zeros((1, CODA_KV_PAGES, 1, CODA_KV_FEAT_DIM), dtype="<f4")
                expected_bytes = CODA_KV_PAGES * 4
                for start in range(0, n_pages, CODA_KV_PAGES):
                    chunk = feats[start : start + CODA_KV_PAGES]
                    count = len(chunk)
                    buf.fill(0.0)
                    buf[0, :count, 0, :] = chunk
                    raw, infer_us = self._client.infer(self.slot, buf.tobytes())
                    if len(raw) != expected_bytes:
                        raise ValueError(f"unexpected {self.slot} output bytes: {len(raw)} != {expected_bytes}")
                    scores = np.frombuffer(raw, dtype="<f4").reshape(CODA_KV_PAGES)
                    if not np.isfinite(scores[:count]).all():
                        raise ValueError(f"non-finite {self.slot} scores")
                    out[start : start + count] = scores[:count]
                    total_us += int(infer_us)
                return out, total_us, "hailo-hub"
            except (OSError, HailoHubSocketError, ValueError):
                pass
        return cpu_score_kv_features(feats), 0, "cpu-fallback"

    def evict_pages(
        self,
        page_features: np.ndarray | Sequence[Sequence[float]],
        *,
        keep_ratio: float | None = None,
        keep_k: int | None = None,
        sink_pages: int | None = None,
        recent_pages: int | None = None,
    ) -> dict[str, Any]:
        """Score ``(N, 32)`` page features and return protected top-K eviction mask."""
        t0 = time.perf_counter()
        try:
            feats = np.asarray(page_features, dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"invalid page_features: {exc}") from None
        if feats.ndim != 2 or feats.shape[1] != CODA_KV_FEAT_DIM or len(feats) == 0:
            raise ValueError(f"page_features must have shape (N, {CODA_KV_FEAT_DIM}) with N > 0")
        if not np.isfinite(feats).all():
            raise ValueError("page_features must be finite")

        eff_ratio = self.keep_ratio if keep_ratio is None else _check_finite(keep_ratio, "keep_ratio")
        if keep_k is not None:
            if isinstance(keep_k, bool) or not isinstance(keep_k, (int, np.integer)) or int(keep_k) < 0:
                raise ValueError(f"keep_k must be a non-negative integer, got {keep_k!r}")
            target_keep = min(len(feats), int(keep_k))
        else:
            if not 0.0 < eff_ratio <= 1.0:
                raise ValueError(f"keep_ratio must be in (0, 1], got {eff_ratio!r}")
            target_keep = min(len(feats), max(1, math.ceil(len(feats) * eff_ratio)))

        eff_sink = self.sink_pages if sink_pages is None else int(sink_pages)
        eff_recent = self.recent_pages if recent_pages is None else int(recent_pages)
        if eff_sink < 0 or eff_recent < 0:
            raise ValueError("sink_pages and recent_pages must be non-negative")

        scores, infer_us, backend = self._score_batches(feats)
        n_pages = len(feats)
        keep_mask = np.zeros(n_pages, dtype=bool)
        if eff_sink > 0:
            keep_mask[: min(eff_sink, n_pages)] = True
        if eff_recent > 0:
            keep_mask[max(0, n_pages - eff_recent) :] = True
        if n_pages > 0:
            # Unconditionally protect the final query page even when recent_pages == 0.
            keep_mask[n_pages - 1] = True

        middle_idx = np.flatnonzero(~keep_mask)
        middle_k = max(0, target_keep - int(keep_mask.sum()))
        if middle_k >= len(middle_idx):
            keep_mask[middle_idx] = True
        elif middle_k > 0:
            order = np.lexsort((middle_idx, -scores[middle_idx]))[:middle_k]
            keep_mask[middle_idx[order]] = True

        hot = np.flatnonzero(keep_mask)
        evicted = np.flatnonzero(~keep_mask)
        total_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            if backend == "hailo-hub":
                self._npu_calls += 1
                self._npu_ms_total += infer_us / 1000.0
            else:
                self._cpu_fallbacks += 1
        return {
            "keep_mask": keep_mask.tolist(),
            "hot_indices": hot.tolist(),
            "evicted_indices": evicted.tolist(),
            "n_pages": n_pages,
            "kept_pages": len(hot),
            "evicted_pages": len(evicted),
            "bandwidth_saved_ratio": round(1.0 - (len(hot) / n_pages), 4),
            "backend": backend,
            "infer_us": infer_us,
            "total_ms": round(total_ms, 3),
        }

    def compact_request(
        self,
        body: Mapping[str, Any],
        *,
        force: bool | None = None,
    ) -> tuple[Mapping[str, Any], dict[str, Any]]:
        """Compact an overlong prompt/message block via ``coda_kv_scorer``, or bypass in <1 us."""
        if force is False or (force is None and not self.enabled):
            return body, {"evicted": False, "bypassed": True}

        kind, locator, text = _find_longest_text_block(body)
        if kind is None or (force is not True and len(text) < self.min_chars):
            with self._lock:
                self._requests += 1
                self._bypassed_requests += 1
            return body, {"evicted": False, "bypassed": True, "chars_before": len(text)}

        eff_recent = max(1, self.recent_pages)
        pages = split_text_pages(text, target_chars=384, max_pages=self.max_pages)
        if len(pages) <= self.sink_pages + eff_recent:
            with self._lock:
                self._requests += 1
                self._bypassed_requests += 1
            return body, {"evicted": False, "bypassed": True, "pages_total": len(pages), "chars_before": len(text)}

        query = _extract_query_text(body, text)
        feats = featurize_text_pages(
            pages,
            query,
            sink_pages=self.sink_pages,
            recent_pages=eff_recent,
            context_tokens=max(1024, len(text) // 4),
        )
        res = self.evict_pages(feats, recent_pages=eff_recent)
        keep_mask = list(res["keep_mask"])
        if keep_mask and not keep_mask[-1]:
            keep_mask[-1] = True
            res["keep_mask"] = keep_mask
            res["kept_pages"] = sum(keep_mask)
            res["evicted_pages"] = len(keep_mask) - res["kept_pages"]
        if res["evicted_pages"] <= 0:
            with self._lock:
                self._requests += 1
                self._bypassed_requests += 1
            return body, {"evicted": False, "bypassed": True, "pages_total": len(pages), "chars_before": len(text)}

        compacted = _rebuild_compacted_text(pages, keep_mask)
        rewritten = _replace_text_block(body, kind, locator, compacted)
        chars_saved = max(0, len(text) - len(compacted))
        with self._lock:
            self._requests += 1
            self._compacted_requests += 1
            self._pages_evicted_total += int(res["evicted_pages"])
            self._chars_saved_total += chars_saved

        return rewritten, {
            "evicted": True,
            "bypassed": False,
            "pages_total": res["n_pages"],
            "pages_kept": res["kept_pages"],
            "pages_evicted": res["evicted_pages"],
            "chars_before": len(text),
            "chars_after": len(compacted),
            "saved_ratio": res["bandwidth_saved_ratio"],
            "backend": res["backend"],
            "infer_us": res["infer_us"],
            "total_ms": res["total_ms"],
        }

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "hub_sock": self.hub_sock,
                "slot": self.slot,
                "min_chars": self.min_chars,
                "keep_ratio": self.keep_ratio,
                "sink_pages": self.sink_pages,
                "recent_pages": self.recent_pages,
                "requests": self._requests,
                "compacted_requests": self._compacted_requests,
                "bypassed_requests": self._bypassed_requests,
                "npu_calls": self._npu_calls,
                "cpu_fallbacks": self._cpu_fallbacks,
                "pages_evicted_total": self._pages_evicted_total,
                "chars_saved_total": self._chars_saved_total,
                "npu_ms_total": round(self._npu_ms_total, 3),
            }


# -------------------------------------------- Invention #2: Tree Pruner --


@dataclass(frozen=True)
class BranchCandidate:
    """Candidate draft branch compatible with ``hccomposer.hybrid_drafter.prune_draft_tree``."""

    branch_id: int
    parent_id: int | None = None
    token_id: int = 0
    source: str = "mtp"
    log_prob: float = -1.0
    depth: int = 0
    prefix_match_len: int = 0
    token_recurrence: float = 0.0
    local_entropy: float = 1.0
    sibling_rank: int = 0
    parent_score: float = 0.0
    length_ratio: float = 1.0

    @classmethod
    def coerce(cls, item: Any, default_id: int) -> BranchCandidate:
        if isinstance(item, BranchCandidate):
            return item
        if isinstance(item, Mapping):
            def _req_int(key: str, default: int) -> int:
                val = item.get(key, default)
                if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
                    raise ValueError(f"candidate.{key} must be an integer, got {val!r}")
                return int(val)

            pid = item.get("parent_id")
            if pid is not None and (isinstance(pid, bool) or not isinstance(pid, (int, np.integer))):
                raise ValueError(f"candidate.parent_id must be an integer or None, got {pid!r}")
            return cls(
                branch_id=_req_int("branch_id", default_id),
                parent_id=None if pid is None else int(pid),
                token_id=_req_int("token_id", 0),
                source=str(item.get("source", "mtp")),
                log_prob=_check_finite(item.get("log_prob", -1.0), "log_prob"),
                depth=_req_int("depth", 0),
                prefix_match_len=_req_int("prefix_match_len", 0),
                token_recurrence=_check_finite(item.get("token_recurrence", 0.0), "token_recurrence"),
                local_entropy=_check_finite(item.get("local_entropy", 1.0), "local_entropy"),
                sibling_rank=_req_int("sibling_rank", 0),
                parent_score=_check_finite(item.get("parent_score", 0.0), "parent_score"),
                length_ratio=_check_finite(item.get("length_ratio", 1.0), "length_ratio"),
            )
        if item is None or isinstance(item, (bool, int, float, str, bytes, bytearray, list, tuple, set, frozenset)):
            raise ValueError(
                f"invalid candidate entry at index {default_id}: expected object/mapping, got {type(item).__name__}"
            )
        if not any(hasattr(item, attr) for attr in ("branch_id", "token_id", "log_prob")):
            raise ValueError(
                f"invalid candidate entry at index {default_id}: {type(item).__name__} lacks candidate fields"
            )
        pid = getattr(item, "parent_id", None)
        return cls(
            branch_id=int(getattr(item, "branch_id", default_id)),
            parent_id=None if pid is None else int(pid),
            token_id=int(getattr(item, "token_id", 0)),
            source=str(getattr(item, "source", "mtp")),
            log_prob=float(getattr(item, "log_prob", -1.0)),
            depth=int(getattr(item, "depth", 0)),
            prefix_match_len=int(getattr(item, "prefix_match_len", 0)),
            token_recurrence=float(getattr(item, "token_recurrence", 0.0)),
            local_entropy=float(getattr(item, "local_entropy", 1.0)),
            sibling_rank=int(getattr(item, "sibling_rank", 0)),
            parent_score=float(getattr(item, "parent_score", 0.0)),
            length_ratio=float(getattr(item, "length_ratio", 1.0)),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "parent_id": self.parent_id,
            "token_id": self.token_id,
            "source": self.source,
            "log_prob": self.log_prob,
            "depth": self.depth,
            "prefix_match_len": self.prefix_match_len,
            "token_recurrence": self.token_recurrence,
            "local_entropy": self.local_entropy,
            "sibling_rank": self.sibling_rank,
            "parent_score": self.parent_score,
            "length_ratio": self.length_ratio,
        }


def featurize_candidate_branches(
    branches: Sequence[BranchCandidate],
    *,
    context_entropy: float = 1.0,
    accept_ema: float = 0.5,
) -> np.ndarray:
    """Strictly prefix-causal ``(N, 64)`` float32 features matching ``draft_tree_pruner.hef``."""
    ctx_ent = _check_finite(context_entropy, "context_entropy")
    acc_ema = float(np.clip(_check_finite(accept_ema, "accept_ema"), 0.0, 1.0))

    n = len(branches)
    if n == 0:
        return np.zeros((0, TREE_FEAT_DIM), dtype=np.float32)

    feats = np.zeros((n, TREE_FEAT_DIM), dtype=np.float32)
    for i, b in enumerate(branches):
        lp = _check_finite(b.log_prob, "log_prob")
        ps = _check_finite(b.parent_score, "parent_score")
        le = max(0.0, _check_finite(b.local_entropy, "local_entropy"))
        rec = max(0.0, _check_finite(b.token_recurrence, "token_recurrence"))
        lr = max(0.0, _check_finite(b.length_ratio, "length_ratio"))
        depth = int(b.depth)
        prefix_len = int(b.prefix_match_len)
        sib_rank = int(b.sibling_rank)
        if depth < 0 or prefix_len < 0 or sib_rank < 0:
            raise ValueError("depth, prefix_match_len, and sibling_rank must be >= 0")

        src_idx = _TREE_SOURCE_INDEX.get(b.source.lower())
        if src_idx is not None:
            feats[i, src_idx] = 1.0

        lp_clip = max(-16.0, min(0.0, lp))
        prob = math.exp(lp_clip)
        inv_depth = 1.0 / (1.0 + depth)
        inv_ent = 1.0 / (1.0 + le)
        inv_rank = 1.0 / (1.0 + sib_rank)

        feats[i, 4] = lp_clip / 4.0
        feats[i, 5] = prob
        feats[i, 6] = min(2.0, depth / 16.0)
        feats[i, 7] = inv_depth
        feats[i, 8] = 1.0 if b.parent_id is None else 0.0
        feats[i, 9] = min(2.0, prefix_len / 16.0)
        feats[i, 10] = min(2.0, math.log1p(prefix_len) / 4.0)
        feats[i, 11] = min(2.0, rec / 8.0)
        feats[i, 12] = min(2.0, math.log1p(rec) / 3.0)
        feats[i, 13] = min(2.0, le / 8.0)
        feats[i, 14] = inv_ent
        feats[i, 15] = min(2.0, sib_rank / 8.0)
        feats[i, 16] = inv_rank
        feats[i, 17] = max(-4.0, min(4.0, ps / 4.0))
        feats[i, 18] = min(2.0, lr / 2.0)

        feats[i, 19] = min(2.0, max(0.0, ctx_ent) / 8.0)
        feats[i, 20] = acc_ema
        feats[i, 21] = max(-2.0, min(2.0, (le - ctx_ent) / 8.0))
        feats[i, 22] = prob * acc_ema
        feats[i, 23] = prob * (acc_ema ** min(depth, 16))
        feats[i, 24] = max(-4.0, min(4.0, (lp_clip - ps) / 4.0))
        feats[i, 25] = (lp_clip * inv_depth) / 4.0
        feats[i, 26] = min(4.0, prefix_len * inv_depth)
        feats[i, 27] = min(4.0, rec * inv_ent)
        feats[i, 28] = prob * inv_rank
        feats[i, 29] = min(2.0, lr * acc_ema)

        if src_idx is not None:
            feats[i, 30 + src_idx] = acc_ema
            feats[i, 34 + src_idx] = prob
            feats[i, 38 + src_idx] = inv_ent

        feats[i, 42] = max(-1.0, min(1.0, (lp_clip - ps) / (4.0 * (1.0 + le))))
        feats[i, 43] = max(-1.0, min(1.0, ps / (4.0 * (1.0 + max(depth - 1, 0)))))
        feats[i, 44] = max(-1.0, min(1.0, (ctx_ent - le) / (2.0 * (1.0 + max(ctx_ent, 0.0)))))
        feats[i, 45] = min(2.0, depth / (1.0 + max(lr, 0.1) * 8.0))
        feats[i, 46] = min(2.0, math.log1p(sib_rank) / 3.0)
        feats[i, 47] = min(1.0, (prefix_len + rec) / (4.0 * (1.0 + depth + sib_rank)))

        tok_phase = float((int(b.token_id) * 2654435761) & 0xFFFF) / 65536.0 * (2.0 * math.pi)
        for k in range(15):
            angle = tok_phase * (1.0 + 0.5 * (k // 2)) + 0.35 * depth + 0.25 * k
            feats[i, 48 + k] = math.sin(angle) if (k % 2 == 0) else math.cos(angle)
        feats[i, 63] = 1.0

    return feats


def _cpu_score_tree_features(feats: np.ndarray) -> np.ndarray:
    return (
        1.25 * feats[:, 5]
        + 0.70 * feats[:, 4]
        + 0.85 * feats[:, 23]
        + 0.55 * feats[:, 17]
        + 0.45 * feats[:, 10]
        + 0.35 * feats[:, 12]
        + 0.40 * feats[:, 14]
        + 0.35 * feats[:, 16]
        + 0.25 * feats[:, 28]
        + 0.20 * feats[:, 29]
        + 0.30 * feats[:, 42]
        + 0.15 * feats[:, 44]
        + 0.15 * feats[:, 47]
        + 0.15 * feats[:, 36]
        + 0.15 * feats[:, 37]
        - 0.35 * feats[:, 6]
        - 0.25 * feats[:, 13]
        - 0.20 * feats[:, 15]
    ).astype(np.float32)


def _select_parent_closed(
    candidates: Sequence[BranchCandidate],
    scores: np.ndarray,
    keep_k: int,
) -> list[BranchCandidate]:
    if keep_k <= 0 or not candidates:
        return []
    id_to_idx: dict[int, int] = {}
    for idx, c in enumerate(candidates):
        if c.branch_id in id_to_idx:
            raise ValueError(f"duplicate branch_id in candidate tree: {c.branch_id}")
        id_to_idx[c.branch_id] = idx

    chains: list[list[int]] = []
    for idx in range(len(candidates)):
        chain: list[int] = []
        seen: set[int] = set()
        cur: int | None = idx
        while cur is not None:
            if cur in seen:
                raise ValueError("cyclic parent_id chain in candidate tree")
            seen.add(cur)
            chain.append(cur)
            pid = candidates[cur].parent_id
            cur = id_to_idx.get(pid) if pid is not None else None
        chain.reverse()
        chains.append(chain)

    def _priority(idx: int) -> tuple[float, int, int]:
        return (-float(scores[idx]), candidates[idx].depth, candidates[idx].branch_id)

    selected: set[int] = set(range(len(candidates))) if keep_k >= len(candidates) else set()
    if not selected:
        for idx in sorted(range(len(candidates)), key=_priority):
            missing = [anc for anc in chains[idx] if anc not in selected]
            if len(selected) + len(missing) <= keep_k:
                selected.update(missing)
                if len(selected) == keep_k:
                    break
    return [candidates[idx] for idx in sorted(selected, key=lambda i: (len(chains[i]), _priority(i)))]


class NpuTreePrunerClient:
    """Invention #2: Hailo-10H ``draft_tree_pruner`` client with parent-closure pruning."""

    def __init__(
        self,
        *,
        hub_sock: str = DEFAULT_HAILO_HUB_SOCK,
        slot: str = TREE_PRUNER_SLOT,
        enabled: bool = True,
        timeout_s: float = 2.0,
    ) -> None:
        self.hub_sock = hub_sock
        self.slot = slot
        self.enabled = bool(enabled)
        self._client = HailoHubSocketClient(hub_sock, timeout_s=timeout_s)
        self._lock = threading.Lock()
        self._requests = 0
        self._npu_calls = 0
        self._cpu_fallbacks = 0
        self._branches_scored_total = 0
        self._branches_kept_total = 0
        self._npu_ms_total = 0.0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> NpuTreePrunerClient | None:
        source = os.environ if env is None else env
        if not _env_truthy(source, "SPLICE_NPU_TREE_PRUNER"):
            return None
        return cls(
            hub_sock=str(source.get("SPLICE_HAILO_HUB_SOCK", "") or "").strip() or DEFAULT_HAILO_HUB_SOCK,
        )

    def _score_batches(self, feats: np.ndarray) -> tuple[np.ndarray, int, str]:
        n = len(feats)
        if self.hub_sock and os.path.exists(self.hub_sock):
            try:
                out = np.empty(n, dtype=np.float32)
                total_us = 0
                buf = np.zeros((1, TREE_MAX_BRANCHES, 1, TREE_FEAT_DIM), dtype="<f4")
                expected_bytes = TREE_MAX_BRANCHES * 4
                for start in range(0, n, TREE_MAX_BRANCHES):
                    chunk = feats[start : start + TREE_MAX_BRANCHES]
                    count = len(chunk)
                    buf.fill(0.0)
                    buf[0, :count, 0, :] = chunk
                    raw, infer_us = self._client.infer(self.slot, buf.tobytes())
                    if len(raw) != expected_bytes:
                        raise ValueError(f"unexpected {self.slot} output bytes: {len(raw)} != {expected_bytes}")
                    scores = np.frombuffer(raw, dtype="<f4").reshape(TREE_MAX_BRANCHES)
                    if not np.isfinite(scores[:count]).all():
                        raise ValueError(f"non-finite {self.slot} scores")
                    out[start : start + count] = scores[:count]
                    total_us += int(infer_us)
                return out, total_us, "hailo-hub"
            except (OSError, HailoHubSocketError, ValueError):
                pass
        return _cpu_score_tree_features(feats), 0, "cpu-fallback"

    def prune(
        self,
        candidates: Sequence[Any],
        *,
        keep_k: int = 8,
        context_entropy: float = 1.0,
        accept_ema: float = 0.5,
    ) -> dict[str, Any]:
        """Score candidates on ``draft_tree_pruner`` and prune via ``hybrid_drafter.prune_draft_tree``."""
        t0 = time.perf_counter()
        if isinstance(keep_k, bool) or not isinstance(keep_k, int) or keep_k < 0:
            raise ValueError(f"keep_k must be a non-negative integer, got {keep_k!r}")
        wrapped = [BranchCandidate.coerce(item, idx) for idx, item in enumerate(candidates)]
        if not wrapped or keep_k == 0:
            total_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self._requests += 1
            return {
                "kept_ids": [],
                "kept": [],
                "backend": "bypass",
                "infer_us": 0,
                "total_ms": round(total_ms, 3),
            }

        feats = featurize_candidate_branches(
            wrapped,
            context_entropy=context_entropy,
            accept_ema=accept_ema,
        )
        scores, infer_us, backend = self._score_batches(feats)
        kept_nodes = prune_draft_tree(
            wrapped,
            keep_k=keep_k,
            pruner=lambda items, k: _select_parent_closed(items, scores, k),
            context_entropy=context_entropy,
            accept_ema=accept_ema,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._requests += 1
            self._branches_scored_total += len(wrapped)
            self._branches_kept_total += len(kept_nodes)
            if backend == "hailo-hub":
                self._npu_calls += 1
                self._npu_ms_total += infer_us / 1000.0
            else:
                self._cpu_fallbacks += 1

        return {
            "kept_ids": [b.branch_id for b in kept_nodes],
            "kept": [b.as_dict() for b in kept_nodes],
            "backend": backend,
            "infer_us": infer_us,
            "total_ms": round(total_ms, 3),
        }

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "hub_sock": self.hub_sock,
                "slot": self.slot,
                "requests": self._requests,
                "npu_calls": self._npu_calls,
                "cpu_fallbacks": self._cpu_fallbacks,
                "branches_scored_total": self._branches_scored_total,
                "branches_kept_total": self._branches_kept_total,
                "npu_ms_total": round(self._npu_ms_total, 3),
            }


# ----------------------------------------- Invention #5: Stream Watchdog --


def is_greedy_request(body: Mapping[str, Any]) -> bool:
    """Strict 0-ULP greedy safety guard: True whenever sampling is deterministic."""
    if body.get("greedy") is True or body.get("do_sample") is False:
        return True
    temp = body.get("temperature")
    if temp is not None and not isinstance(temp, bool):
        try:
            if float(temp) <= 0.0:
                return True
        except (TypeError, ValueError, OverflowError):
            pass
    top_p = body.get("top_p")
    if top_p is not None and not isinstance(top_p, bool):
        try:
            if float(top_p) <= 0.0:
                return True
        except (TypeError, ValueError, OverflowError):
            pass
    top_k = body.get("top_k")
    if top_k is not None and not isinstance(top_k, bool):
        try:
            if float(top_k) == 1.0:
                return True
        except (TypeError, ValueError, OverflowError):
            pass
    return False


def _detect_ngram_recurrence(tokens: Sequence[str]) -> tuple[int, float]:
    """Return ``(recurrence_count, unique_ratio)`` over the recent token tail."""
    tail = tokens[-64:]
    n = len(tail)
    if n < 6:
        return 0, 1.0
    unique_ratio = len(set(tail)) / n
    max_rep = 0

    # Check consecutive repeating n-grams (n=1..12) from the stream tail.
    for span in range(1, min(13, n // 2 + 1)):
        pat = tuple(tail[-span:])
        reps = 1
        pos = n - 2 * span
        while pos >= 0 and tuple(tail[pos : pos + span]) == pat:
            reps += 1
            pos -= span
        if reps > max_rep:
            max_rep = reps

    # Check non-contiguous 3-gram and 4-gram frequency in the last 48 tokens.
    recent = tail[-48:]
    for gram in (3, 4):
        if len(recent) >= gram * 2:
            counts = Counter(tuple(recent[i : i + gram]) for i in range(len(recent) - gram + 1))
            top = counts.most_common(1)[0][1]
            if top > max_rep:
                max_rep = top

    if n >= 24 and unique_ratio < 0.25:
        max_rep = max(max_rep, 5)
    return max_rep, unique_ratio


@dataclass(frozen=True)
class WatchdogCheck:
    """Result of one causal mid-stream watchdog evaluation."""

    triggered: bool = False
    reason: str = "ok"
    tokens_generated: int = 0
    npu_infer_us: int = 0
    backend: str = "none"
    streak: int = 0
    recurrence: int = 0
    hazard_score: float = 0.0


class WatchdogStreamMonitor:
    """Per-stream causal 8-frame monitor feeding ``tier2_temporal_arbiter.hef``."""

    def __init__(self, watchdog: NpuStreamWatchdog) -> None:
        self._wd = watchdog
        self._tokens: list[str] = []
        self._next_check = watchdog.check_every
        self._count = 0
        self._mean = np.zeros(ARBITER_BASE_DIM, dtype=np.float64)
        self._m2 = np.zeros(ARBITER_BASE_DIM, dtype=np.float64)
        self._window: deque[np.ndarray] = deque(maxlen=ARBITER_FRAMES)
        self._streak = 0
        self._prev_hazard = False
        self._last_check = WatchdogCheck()

    @property
    def tokens_generated(self) -> int:
        return len(self._tokens)

    @property
    def last_check(self) -> WatchdogCheck:
        return self._last_check

    def _build_frame(self, recurrence: int, unique_ratio: float) -> np.ndarray:
        tail = self._tokens[-64:]
        tail_text = " ".join(tail)
        char_counts = Counter(tail_text)
        total_chars = max(1, len(tail_text))
        char_ent = 0.0
        for c in char_counts.values():
            p = c / total_chars
            char_ent -= p * math.log2(p)

        progress = min(1.0, len(self._tokens) / 256.0)
        rec_norm = min(1.0, recurrence / 8.0)
        base = np.array(
            [
                progress,
                min(4.0, len(tail) / 16.0),
                unique_ratio,
                1.0 - unique_ratio,
                min(6.0, char_ent),
                rec_norm,
                1.0 if recurrence >= 3 else 0.0,
                0.02 + 0.05 * rec_norm,
            ],
            dtype=np.float32,
        )
        feat64 = base.astype(np.float64)
        self._count += 1
        delta = feat64 - self._mean
        self._mean += delta / float(self._count)
        self._m2 += delta * (feat64 - self._mean)
        self._window.append(base)

        pad_n = ARBITER_FRAMES - len(self._window)
        win = np.stack(([self._window[0]] * pad_n) + list(self._window), axis=0).astype(np.float32)
        mean_f = self._mean.astype(np.float32)
        std_f = np.maximum(np.sqrt(np.maximum(self._m2 / float(self._count), 0.0)), 1e-3).astype(np.float32)
        norm_w = np.clip((win - mean_f) / std_f, -6.0, 6.0)
        diffs = np.zeros_like(norm_w)
        diffs[1:] = norm_w[1:] - norm_w[:-1]
        run_mean = np.cumsum(norm_w, axis=0) / np.arange(1, ARBITER_FRAMES + 1, dtype=np.float32)[:, None]
        run_abs = np.abs(norm_w - run_mean)

        frame = np.zeros((ARBITER_FRAMES, ARBITER_FEAT_DIM), dtype=np.float32)
        frame[:, 0:8] = norm_w
        frame[:, 8:16] = np.clip(diffs, -6.0, 6.0)
        frame[:, 16:24] = run_mean
        frame[:, 24:32] = np.clip(run_abs, 0.0, 6.0)

        tok_tail = self._tokens[-ARBITER_FRAMES:]
        if tok_tail and len(tok_tail) < ARBITER_FRAMES:
            tok_tail = [tok_tail[0]] * (ARBITER_FRAMES - len(tok_tail)) + tok_tail

        for k in range(ARBITER_FRAMES):
            if tok_tail:
                frame[k, 32 + (_stable_hash(tok_tail[k]) % 24)] = 1.0
            frame[k, 56] = 0.0
            frame[k, 57] = rec_norm
            frame[k, 58] = progress
            frame[k, 59] = float(k) / float(ARBITER_FRAMES - 1)
            frame[k, 60] = unique_ratio
            frame[k, 61] = min(6.0, char_ent)
            frame[k, 62] = 1.0 if self._prev_hazard else 0.0
            frame[k, 63] = 1.0

        return np.ascontiguousarray(frame.reshape(1, 1, ARBITER_FRAMES, ARBITER_FEAT_DIM), dtype=np.float32)

    def feed(self, text_delta: str) -> WatchdogCheck:
        """Append generated text delta and evaluate when the token cadence hits."""
        if not text_delta:
            return self._last_check
        pieces = _WORD_RE.findall(text_delta.lower())
        if not pieces:
            stripped = text_delta.strip()
            if stripped:
                pieces = [stripped[:16]]
        self._tokens.extend(pieces)

        while len(self._tokens) >= self._next_check:
            self._next_check += self._wd.check_every
            check = self._evaluate()
            self._last_check = check
            if check.triggered:
                return check
        return self._last_check

    def _evaluate(self) -> WatchdogCheck:
        recurrence, unique_ratio = _detect_ngram_recurrence(self._tokens)
        frame = self._build_frame(recurrence, unique_ratio)
        logits, infer_us, backend = self._wd._score_frame(frame, recurrence)
        h8, h16, hloop, hveto = float(logits[8]), float(logits[9]), float(logits[10]), float(logits[11])

        arbiter_hazard = (h8 >= 0.50) or (h16 >= 0.40) or (hloop >= 0.65)
        acute_arbiter = h8 >= 2.0
        text_loop = recurrence >= 4
        hazard_now = text_loop or (arbiter_hazard and recurrence >= 2) or acute_arbiter

        self._prev_hazard = hazard_now
        self._streak = (self._streak + 1) if hazard_now else 0
        hazard_score = max(
            _sigmoid(h8),
            _sigmoid(h16),
            _sigmoid(hloop),
            _sigmoid(hveto),
            min(1.0, recurrence / 8.0) if hazard_now else 0.0,
        )
        triggered = self._streak >= self._wd.min_streak
        reason = "ok"
        if triggered:
            if acute_arbiter:
                reason = f"{backend}_acute_spiral"
            elif text_loop:
                reason = f"{backend}_ngram_repetition_loop"
            else:
                reason = f"{backend}_arbiter_corroborated_loop"
            self._wd._record_spiral()

        return WatchdogCheck(
            triggered=triggered,
            reason=reason,
            tokens_generated=len(self._tokens),
            npu_infer_us=infer_us,
            backend=backend,
            streak=self._streak,
            recurrence=recurrence,
            hazard_score=round(float(hazard_score), 4),
        )


class NpuStreamWatchdog:
    """Invention #5: Mid-stream degeneration watchdog on ``tier2_temporal_arbiter``."""

    def __init__(
        self,
        *,
        hub_sock: str = DEFAULT_HAILO_HUB_SOCK,
        slot: str = ARBITER_SLOT,
        enabled: bool = True,
        check_every: int = 16,
        min_streak: int = 2,
        timeout_s: float = 0.5,
    ) -> None:
        if check_every < 1:
            raise ValueError("check_every must be >= 1")
        if min_streak < 1:
            raise ValueError("min_streak must be >= 1")
        self.hub_sock = hub_sock
        self.slot = slot
        self.enabled = bool(enabled)
        self.check_every = int(check_every)
        self.min_streak = int(min_streak)
        self._client = HailoHubSocketClient(hub_sock, timeout_s=timeout_s)
        self._lock = threading.Lock()
        self._streams_monitored = 0
        self._greedy_bypassed = 0
        self._checks_total = 0
        self._npu_calls = 0
        self._cpu_fallbacks = 0
        self._spirals_detected = 0
        self._aborted_streams = 0
        self._recoveries_attempted = 0
        self._recoveries_succeeded = 0
        self._npu_ms_total = 0.0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> NpuStreamWatchdog | None:
        source = os.environ if env is None else env
        if not _env_truthy(source, "SPLICE_NPU_WATCHDOG"):
            return None
        return cls(
            hub_sock=str(source.get("SPLICE_HAILO_HUB_SOCK", "") or "").strip() or DEFAULT_HAILO_HUB_SOCK,
            check_every=_env_int(source, "SPLICE_NPU_WATCHDOG_CHECK_EVERY", 16, min_val=1),
            min_streak=_env_int(source, "SPLICE_NPU_WATCHDOG_MIN_STREAK", 2, min_val=1),
        )

    @staticmethod
    def is_greedy(body: Mapping[str, Any]) -> bool:
        return is_greedy_request(body)

    def note_greedy_bypass(self) -> None:
        with self._lock:
            self._greedy_bypassed += 1

    def note_recovery(self, *, succeeded: bool) -> None:
        with self._lock:
            self._recoveries_attempted += 1
            if succeeded:
                self._recoveries_succeeded += 1

    def note_stream_abort(self) -> None:
        with self._lock:
            self._aborted_streams += 1

    def _record_spiral(self) -> None:
        with self._lock:
            self._spirals_detected += 1

    def start_stream(self, body: Mapping[str, Any]) -> WatchdogStreamMonitor | None:
        """Return a per-stream monitor, or ``None`` if disabled or greedy (0-ULP guard)."""
        if not self.enabled:
            return None
        if self.is_greedy(body):
            self.note_greedy_bypass()
            return None
        with self._lock:
            self._streams_monitored += 1
        return WatchdogStreamMonitor(self)

    def check_text(self, text: str, *, body: Mapping[str, Any]) -> WatchdogCheck:
        """Check a complete buffered reply using the same causal cadence and greedy guard."""
        monitor = self.start_stream(body)
        if monitor is None:
            return WatchdogCheck()
        return monitor.feed(text)

    @staticmethod
    def build_recovery_body(body: Mapping[str, Any]) -> dict[str, Any]:
        """Build a non-mutating single-retry body with bumped repetition/frequency penalties."""
        recovered = dict(body)
        cur_freq = recovered.get("frequency_penalty", 0.0)
        freq = float(cur_freq) if isinstance(cur_freq, (int, float)) and not isinstance(cur_freq, bool) else 0.0
        recovered["frequency_penalty"] = round(min(1.5, max(freq + 0.35, 0.45)), 3)

        cur_rep = recovered.get("repetition_penalty", 1.0)
        rep = float(cur_rep) if isinstance(cur_rep, (int, float)) and not isinstance(cur_rep, bool) else 1.0
        recovered["repetition_penalty"] = round(min(1.4, max(rep + 0.10, 1.15)), 3)
        return recovered

    def _score_frame(self, frame: np.ndarray, recurrence: int) -> tuple[np.ndarray, int, str]:
        if self.hub_sock and os.path.exists(self.hub_sock):
            try:
                raw, infer_us = self._client.infer(self.slot, np.ascontiguousarray(frame, dtype="<f4").tobytes())
                if len(raw) != ARBITER_OUT_DIM * 4:
                    raise ValueError(f"unexpected {self.slot} output bytes: {len(raw)} != {ARBITER_OUT_DIM * 4}")
                vec = np.frombuffer(raw, dtype="<f4").copy()
                if not np.isfinite(vec).all():
                    raise ValueError(f"non-finite {self.slot} logits")
                with self._lock:
                    self._checks_total += 1
                    self._npu_calls += 1
                    self._npu_ms_total += int(infer_us) / 1000.0
                return vec, int(infer_us), "hailo-hub"
            except (OSError, HailoHubSocketError, ValueError):
                pass

        vec = np.zeros(ARBITER_OUT_DIM, dtype=np.float32)
        vec[8] = 1.5 if recurrence >= 6 else -1.5
        vec[9] = 1.0 if recurrence >= 4 else -1.5
        vec[10] = 2.0 * (min(8.0, float(recurrence)) / 8.0) - 0.5
        vec[11] = -0.5
        with self._lock:
            self._checks_total += 1
            self._cpu_fallbacks += 1
        return vec, 0, "cpu-fallback"

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "hub_sock": self.hub_sock,
                "slot": self.slot,
                "check_every": self.check_every,
                "min_streak": self.min_streak,
                "streams_monitored": self._streams_monitored,
                "greedy_bypassed": self._greedy_bypassed,
                "checks_total": self._checks_total,
                "npu_calls": self._npu_calls,
                "cpu_fallbacks": self._cpu_fallbacks,
                "spirals_detected": self._spirals_detected,
                "aborted_streams": self._aborted_streams,
                "recoveries_attempted": self._recoveries_attempted,
                "recoveries_succeeded": self._recoveries_succeeded,
                "npu_ms_total": round(self._npu_ms_total, 3),
            }
