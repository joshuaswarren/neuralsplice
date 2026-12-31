"""Live NPU Sparse-KV Eviction Mask built on Coda certified page selection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from .coda import (
    CODA_KV_FEAT_DIM,
    _best,
    _Bounds,
    _certify,
    _matrix,
    featurize_kv_pages,
    score_pages_via_hub,
)
from .hailo import (
    DEFAULT_HAILO_HUB_SOCK,
    DEFAULT_HAILO_TIMEOUT_MS,
    HailoHubClient,
    HailoUnavailable,
    hailo_hub_available,
)

DEFAULT_CODA_HUB_SLOT = 'coda_kv_scorer'
DEFAULT_SINK_PAGES = 4
DEFAULT_RECENT_PAGES = 8

EvictionSource = Literal['hailo-hub', 'cpu-fallback']

__all__ = [
    'DEFAULT_CODA_HUB_SLOT',
    'DEFAULT_RECENT_PAGES',
    'DEFAULT_SINK_PAGES',
    'CertifiedKvEvictionMask',
    'NpuSparseKvEvictor',
    'cpu_score_kv_features',
    'pack_page_mask',
    'protected_page_mask',
    'select_eviction_mask',
    'unpack_page_mask',
]


@dataclass(frozen=True)
class CertifiedKvEvictionMask:
    """Certified KV eviction mask and packed little-endian bitset for SHM handoff."""

    keep_mask: np.ndarray
    packed_bitmask: bytes
    hot_indices: np.ndarray
    evicted_indices: np.ndarray
    bandwidth_saved_ratio: float
    npu_us: int
    source: EvictionSource
    kv_budget_pct: float = 100.0


def pack_page_mask(keep_mask: np.ndarray) -> bytes:
    """Pack a 1-D boolean keep mask into a little-endian bitset (page i -> bit i&7 of byte i>>3)."""
    mask = np.asarray(keep_mask, dtype=bool)
    if mask.ndim != 1:
        raise ValueError(f'keep_mask must be 1-D, got shape {mask.shape}')
    if mask.size == 0:
        return b''
    return np.packbits(mask.astype(np.uint8), bitorder='little').tobytes()


def unpack_page_mask(packed: bytes | bytearray | memoryview, n_pages: int) -> np.ndarray:
    """Unpack a little-endian bitset back into a 1-D boolean keep mask of length n_pages."""
    if isinstance(n_pages, bool) or not isinstance(n_pages, (int, np.integer)) or int(n_pages) < 0:
        raise ValueError(f'n_pages must be a non-negative integer, got {n_pages!r}')
    count = int(n_pages)
    if count == 0:
        return np.zeros(0, dtype=bool)
    needed = (count + 7) // 8
    buf = memoryview(packed)
    if len(buf) < needed:
        raise ValueError(f'packed bitmask too short: got {len(buf)} bytes, need {needed} for {count} pages')
    bits = np.unpackbits(np.frombuffer(buf[:needed], dtype=np.uint8), bitorder='little')
    return bits[:count].astype(bool)


def _validate_features(page_features: np.ndarray) -> np.ndarray:
    feats = np.asarray(page_features, dtype=np.float32)
    if feats.ndim != 2 or feats.shape[1] != CODA_KV_FEAT_DIM or len(feats) == 0:
        raise ValueError(f'page_features must have shape (N, {CODA_KV_FEAT_DIM}) with N > 0')
    if not np.isfinite(feats).all():
        raise ValueError('page_features must be finite')
    return feats


def _resolve_target_keep(n_pages: int, keep_ratio: float, keep_k: int | None) -> int:
    if keep_k is not None:
        if isinstance(keep_k, bool) or not isinstance(keep_k, (int, np.integer)) or int(keep_k) < 0:
            raise ValueError(f'keep_k must be a non-negative integer, got {keep_k!r}')
        return min(n_pages, int(keep_k))
    if isinstance(keep_ratio, bool) or not math.isfinite(keep_ratio) or not (0.0 < keep_ratio <= 1.0):
        raise ValueError(f'keep_ratio must be finite and in (0, 1], got {keep_ratio!r}')
    return min(n_pages, max(1, math.ceil(n_pages * keep_ratio)))


def protected_page_mask(
    n_pages: int,
    *,
    sink_pages: int = DEFAULT_SINK_PAGES,
    recent_pages: int = DEFAULT_RECENT_PAGES,
) -> np.ndarray:
    """Return boolean mask of sink [0..sink_pages) and recent [n_pages-recent_pages..n_pages) pages."""
    if isinstance(n_pages, bool) or n_pages <= 0:
        raise ValueError(f'n_pages must be positive, got {n_pages!r}')
    if isinstance(sink_pages, bool) or sink_pages < 0:
        raise ValueError(f'sink_pages must be non-negative, got {sink_pages!r}')
    if isinstance(recent_pages, bool) or recent_pages < 0:
        raise ValueError(f'recent_pages must be non-negative, got {recent_pages!r}')
    mask = np.zeros(n_pages, dtype=bool)
    if sink_pages > 0:
        mask[:min(sink_pages, n_pages)] = True
    if recent_pages > 0:
        mask[max(0, n_pages - recent_pages):] = True
    return mask


def cpu_score_kv_features(page_features: np.ndarray) -> np.ndarray:
    """Deterministic CPU reference scorer matching coda_kv_scorer feature importance."""
    feats = _validate_features(page_features)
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


def _build_mask(keep_mask: np.ndarray, npu_us: int, source: EvictionSource) -> CertifiedKvEvictionMask:
    km = np.array(keep_mask, dtype=bool, copy=True)
    hot = np.flatnonzero(km).astype(np.int64, copy=False)
    evicted = np.flatnonzero(~km).astype(np.int64, copy=False)
    km.flags.writeable = False
    hot.flags.writeable = False
    evicted.flags.writeable = False
    kept_ratio = float(len(hot)) / float(len(km))
    return CertifiedKvEvictionMask(
        keep_mask=km,
        packed_bitmask=pack_page_mask(km),
        hot_indices=hot,
        evicted_indices=evicted,
        bandwidth_saved_ratio=1.0 - kept_ratio,
        npu_us=int(npu_us),
        source=source,
        kv_budget_pct=100.0 * kept_ratio,
    )


def select_eviction_mask(
    scores: np.ndarray,
    *,
    keep_ratio: float = 0.25,
    keep_k: int | None = None,
    sink_pages: int = DEFAULT_SINK_PAGES,
    recent_pages: int = DEFAULT_RECENT_PAGES,
    npu_us: int = 0,
    source: EvictionSource = 'cpu-fallback',
) -> CertifiedKvEvictionMask:
    """Enforce sink/recent protection and deterministic age-broken top-K on finite page scores."""
    arr = np.asarray(scores, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f'scores must be a non-empty 1-D array, got shape {arr.shape}')
    if not np.isfinite(arr).all():
        raise ValueError('scores must be finite')

    n_pages = len(arr)
    target_keep = _resolve_target_keep(n_pages, keep_ratio, keep_k)
    keep_mask = protected_page_mask(n_pages, sink_pages=sink_pages, recent_pages=recent_pages)
    middle_indices = np.flatnonzero(~keep_mask)
    middle_k = max(0, target_keep - int(keep_mask.sum()))
    if middle_k >= len(middle_indices):
        keep_mask[middle_indices] = True
    elif middle_k > 0:
        chosen = _best(middle_indices, arr[middle_indices], middle_k)
        keep_mask[middle_indices[chosen]] = True
    return _build_mask(keep_mask, npu_us, source)


class NpuSparseKvEvictor:
    """Live NPU sparse-KV eviction mask producer using hailo-hub coda_kv_scorer."""

    def __init__(
        self,
        client: HailoHubClient | None = None,
        *,
        sock_path: str | Path | None = None,
        slot: str = DEFAULT_CODA_HUB_SLOT,
        timeout_ms: int = DEFAULT_HAILO_TIMEOUT_MS,
        sink_pages: int = DEFAULT_SINK_PAGES,
        recent_pages: int = DEFAULT_RECENT_PAGES,
        allow_cpu_fallback: bool = True,
    ) -> None:
        if not slot or not isinstance(slot, str):
            raise ValueError('slot must be a non-empty string')
        if isinstance(timeout_ms, bool) or timeout_ms <= 0:
            raise ValueError('timeout_ms must be positive')
        if isinstance(sink_pages, bool) or sink_pages < 0:
            raise ValueError('sink_pages must be non-negative')
        if isinstance(recent_pages, bool) or recent_pages < 0:
            raise ValueError('recent_pages must be non-negative')
        self._client = client
        self._sock_path = sock_path
        self.slot = slot
        self.timeout_ms = int(timeout_ms)
        self.sink_pages = int(sink_pages)
        self.recent_pages = int(recent_pages)
        self.allow_cpu_fallback = bool(allow_cpu_fallback)
        self.hub_calls = 0
        self.fallback_calls = 0
        self.last_error: str | None = None

    def _resolve_client(self, timeout_ms: int) -> HailoHubClient | None:
        if self._client is not None:
            return self._client
        if hailo_hub_available(self._sock_path):
            return HailoHubClient(self._sock_path, timeout_ms=timeout_ms)
        return None

    def _resolve_overrides(
        self,
        *,
        sink_pages: int | None,
        recent_pages: int | None,
        timeout_ms: int | None,
        allow_cpu_fallback: bool | None,
    ) -> tuple[int, int, int, bool]:
        eff_sink = self.sink_pages if sink_pages is None else sink_pages
        eff_recent = self.recent_pages if recent_pages is None else recent_pages
        eff_timeout = self.timeout_ms if timeout_ms is None else timeout_ms
        eff_fallback = self.allow_cpu_fallback if allow_cpu_fallback is None else bool(allow_cpu_fallback)
        if isinstance(eff_sink, bool) or eff_sink < 0:
            raise ValueError('sink_pages must be non-negative')
        if isinstance(eff_recent, bool) or eff_recent < 0:
            raise ValueError('recent_pages must be non-negative')
        if isinstance(eff_timeout, bool) or eff_timeout <= 0:
            raise ValueError('timeout_ms must be positive')
        return int(eff_sink), int(eff_recent), int(eff_timeout), eff_fallback

    def _score_features(
        self,
        feats: np.ndarray,
        *,
        timeout_ms: int,
        allow_cpu_fallback: bool,
    ) -> tuple[np.ndarray, int, EvictionSource]:
        client = self._resolve_client(timeout_ms)
        if client is not None:
            try:
                scores, npu_us = score_pages_via_hub(
                    client, feats, slot=self.slot, timeout_ms=timeout_ms,
                )
                self.hub_calls += 1
                self.last_error = None
                return scores, int(npu_us), 'hailo-hub'
            except (HailoUnavailable, TimeoutError, OSError, RuntimeError, ValueError) as exc:
                self.last_error = str(exc)
                if not allow_cpu_fallback:
                    raise
        elif not allow_cpu_fallback:
            sock_label = self._sock_path or DEFAULT_HAILO_HUB_SOCK
            raise HailoUnavailable(f'hailo-hub socket unavailable at {sock_label}')

        self.fallback_calls += 1
        return cpu_score_kv_features(feats), 0, 'cpu-fallback'

    def evict_features(
        self,
        page_features: np.ndarray,
        *,
        keep_ratio: float = 0.25,
        keep_k: int | None = None,
        sink_pages: int | None = None,
        recent_pages: int | None = None,
        timeout_ms: int | None = None,
        allow_cpu_fallback: bool | None = None,
    ) -> CertifiedKvEvictionMask:
        """Score precomputed (N_pages, 32) KV features and build a protected eviction mask."""
        feats = _validate_features(page_features)
        eff_sink, eff_recent, eff_timeout, eff_fallback = self._resolve_overrides(
            sink_pages=sink_pages,
            recent_pages=recent_pages,
            timeout_ms=timeout_ms,
            allow_cpu_fallback=allow_cpu_fallback,
        )
        _resolve_target_keep(len(feats), keep_ratio, keep_k)
        scores, npu_us, source = self._score_features(
            feats, timeout_ms=eff_timeout, allow_cpu_fallback=eff_fallback,
        )
        return select_eviction_mask(
            scores,
            keep_ratio=keep_ratio,
            keep_k=keep_k,
            sink_pages=eff_sink,
            recent_pages=eff_recent,
            npu_us=npu_us,
            source=source,
        )

    def evict(
        self,
        summaries: np.ndarray,
        query: np.ndarray,
        *,
        keep_ratio: float = 0.25,
        keep_k: int | None = None,
        context_tokens: int = 32768,
        hit_streaks: np.ndarray | None = None,
        certify: bool = True,
        sink_pages: int | None = None,
        recent_pages: int | None = None,
        timeout_ms: int | None = None,
        allow_cpu_fallback: bool | None = None,
    ) -> CertifiedKvEvictionMask:
        """Score (N_pages, 256) KV summaries with certified top-K middle selection and sink/recent protection."""
        keys = _matrix(summaries, 'summaries')
        q = _matrix(query, 'query')
        eff_sink, eff_recent, eff_timeout, eff_fallback = self._resolve_overrides(
            sink_pages=sink_pages,
            recent_pages=recent_pages,
            timeout_ms=timeout_ms,
            allow_cpu_fallback=allow_cpu_fallback,
        )
        n_pages = len(keys)
        target_keep = _resolve_target_keep(n_pages, keep_ratio, keep_k)
        feats = featurize_kv_pages(keys, q, context_tokens=context_tokens, hit_streaks=hit_streaks)
        scores, npu_us, source = self._score_features(
            feats, timeout_ms=eff_timeout, allow_cpu_fallback=eff_fallback,
        )

        if not certify:
            return select_eviction_mask(
                scores,
                keep_ratio=keep_ratio,
                keep_k=keep_k,
                sink_pages=eff_sink,
                recent_pages=eff_recent,
                npu_us=npu_us,
                source=source,
            )

        keep_mask = protected_page_mask(
            n_pages, sink_pages=eff_sink, recent_pages=eff_recent,
        )
        middle_indices = np.flatnonzero(~keep_mask)
        middle_k = max(0, target_keep - int(keep_mask.sum()))
        if middle_k >= len(middle_indices):
            keep_mask[middle_indices] = True
        elif middle_k > 0:
            middle_keys = keys[middle_indices]
            upper = _Bounds(middle_keys).upper(slice(None), q)
            chosen_local, _, _ = _certify(middle_keys, upper, q, scores[middle_indices], middle_k)
            keep_mask[middle_indices[chosen_local]] = True
        return _build_mask(keep_mask, npu_us, source)
