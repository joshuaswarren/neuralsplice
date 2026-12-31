"""Unit tests for hccomposer.kv_retire NPU eviction protocol (strictly lane-isolated)."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from hccomposer.kv_retire import (
    RetirementPolicy,
    SlotRetirement,
    Verdict,
    rank_pages_for_retirement,
)


@dataclass(frozen=True)
class _FakeMask:
    evicted_indices: list[int]


class _FakeEvictor:
    """Duck-typed SparseKvEvictor double honoring per-call safety overrides."""

    def __init__(
        self,
        *,
        sink_pages: int = 0,
        recent_pages: int = 0,
        timeout_ms: int = 2000,
        allow_cpu_fallback: bool = True,
        raise_exc: Exception | None = None,
        delay_ms: int = 0,
        ignore_protection: bool = False,
    ) -> None:
        self.sink_pages = sink_pages
        self.recent_pages = recent_pages
        self.timeout_ms = timeout_ms
        self.allow_cpu_fallback = allow_cpu_fallback
        self.raise_exc = raise_exc
        self.delay_ms = delay_ms
        self.ignore_protection = ignore_protection
        self.calls: list[tuple[str, dict]] = []

    def _compute(
        self,
        n_pages: int,
        *,
        keep_ratio: float,
        keep_k: int | None,
        sink_pages: int | None,
        recent_pages: int | None,
        timeout_ms: int | None,
        allow_cpu_fallback: bool | None,
    ) -> _FakeMask:
        eff_sink = self.sink_pages if sink_pages is None else sink_pages
        eff_recent = self.recent_pages if recent_pages is None else recent_pages
        eff_timeout = self.timeout_ms if timeout_ms is None else timeout_ms
        eff_fallback = self.allow_cpu_fallback if allow_cpu_fallback is None else allow_cpu_fallback

        if self.delay_ms > eff_timeout and not eff_fallback:
            raise TimeoutError("simulated hub timeout")
        if self.raise_exc is not None and not eff_fallback:
            raise self.raise_exc
        if self.ignore_protection:
            return _FakeMask(evicted_indices=list(range(n_pages)))

        protected = set(range(min(eff_sink, n_pages)))
        if eff_recent > 0:
            protected |= set(range(max(0, n_pages - eff_recent), n_pages))
        target_keep = min(n_pages, keep_k) if keep_k is not None else max(1, int(n_pages * keep_ratio))
        middle = [i for i in range(n_pages) if i not in protected]
        middle_keep = max(0, target_keep - len(protected))
        return _FakeMask(evicted_indices=middle[middle_keep:])

    def evict(
        self,
        summaries,
        query,
        *,
        keep_ratio: float = 0.25,
        keep_k: int | None = None,
        context_tokens: int = 32768,
        hit_streaks=None,
        certify: bool = True,
        sink_pages: int | None = None,
        recent_pages: int | None = None,
        timeout_ms: int | None = None,
        allow_cpu_fallback: bool | None = None,
    ) -> _FakeMask:
        self.calls.append((
            "evict",
            {
                "certify": certify,
                "context_tokens": context_tokens,
                "hit_streaks": hit_streaks,
                "sink_pages": sink_pages,
                "recent_pages": recent_pages,
                "timeout_ms": timeout_ms,
                "allow_cpu_fallback": allow_cpu_fallback,
            },
        ))
        return self._compute(
            len(summaries),
            keep_ratio=keep_ratio,
            keep_k=keep_k,
            sink_pages=sink_pages,
            recent_pages=recent_pages,
            timeout_ms=timeout_ms,
            allow_cpu_fallback=allow_cpu_fallback,
        )

    def evict_features(
        self,
        page_features,
        *,
        keep_ratio: float = 0.25,
        keep_k: int | None = None,
        sink_pages: int | None = None,
        recent_pages: int | None = None,
        timeout_ms: int | None = None,
        allow_cpu_fallback: bool | None = None,
    ) -> _FakeMask:
        self.calls.append((
            "evict_features",
            {
                "sink_pages": sink_pages,
                "recent_pages": recent_pages,
                "timeout_ms": timeout_ms,
                "allow_cpu_fallback": allow_cpu_fallback,
            },
        ))
        return self._compute(
            len(page_features),
            keep_ratio=keep_ratio,
            keep_k=keep_k,
            sink_pages=sink_pages,
            recent_pages=recent_pages,
            timeout_ms=timeout_ms,
            allow_cpu_fallback=allow_cpu_fallback,
        )


def test_rank_pages_certified_evict_when_keys_and_queries_supplied():
    ev = _FakeEvictor()
    keys = [[0.0] * 4 for _ in range(64)]
    queries = [[1.0] * 4]
    retired = rank_pages_for_retirement(
        keys=keys,
        queries=queries,
        keep_ratio=0.25,
        sink_pages=4,
        recent_pages=8,
        context_tokens=131072,
        fallback_to_cpu=False,
        evictor=ev,
    )
    assert len(ev.calls) == 1
    method, kwargs = ev.calls[0]
    assert method == "evict"
    assert kwargs["certify"] is True
    assert kwargs["context_tokens"] == 131072
    assert kwargs["sink_pages"] == 4
    assert kwargs["recent_pages"] == 8
    assert kwargs["allow_cpu_fallback"] is False
    assert len(retired) == 48
    assert all(4 <= p < 56 for p in retired)

    with pytest.raises(ValueError, match="together"):
        rank_pages_for_retirement(keys=keys, evictor=ev)
    with pytest.raises(ValueError, match="provide either"):
        rank_pages_for_retirement(evictor=ev)


def test_rank_pages_none_evictor_fails_closed_and_validates_bounds():
    feats = [[0.0] * 32 for _ in range(32)]
    assert rank_pages_for_retirement(feats, evictor=None) == []
    assert rank_pages_for_retirement(keys=[[0.0] * 4] * 16, queries=[[1.0] * 4], evictor=None) == []

    with pytest.raises(ValueError, match="sink_pages"):
        rank_pages_for_retirement(feats, sink_pages=-1, evictor=None)
    with pytest.raises(ValueError, match="recent_pages"):
        rank_pages_for_retirement(feats, recent_pages=-1, evictor=None)
    with pytest.raises(ValueError, match="timeout_ms"):
        rank_pages_for_retirement(feats, timeout_ms=0, evictor=None)


def test_rank_pages_injected_evictor_enforces_caller_protection_fallback_and_timeout():
    feats = [[0.0] * 32 for _ in range(16)]
    permissive = _FakeEvictor(
        sink_pages=0,
        recent_pages=0,
        timeout_ms=2000,
        allow_cpu_fallback=True,
        raise_exc=RuntimeError("hub unavailable"),
    )

    # Caller's fallback_to_cpu=False overrides injected evictor's allow_cpu_fallback=True.
    assert rank_pages_for_retirement(feats, keep_k=0, fallback_to_cpu=False, evictor=permissive) == []

    # Caller's default sink_pages=4 / recent_pages=8 protect [0..3] and [8..15] without mutating evictor.
    retired = rank_pages_for_retirement(feats, keep_k=0, fallback_to_cpu=True, evictor=permissive)
    assert retired == [4, 5, 6, 7]
    assert permissive.sink_pages == 0 and permissive.recent_pages == 0

    # Even a buggy evictor that ignores sink/recent cannot retire protected pages.
    buggy = _FakeEvictor(ignore_protection=True)
    assert rank_pages_for_retirement(feats, sink_pages=4, recent_pages=8, evictor=buggy) == [4, 5, 6, 7]

    # Caller's timeout_ms=25 overrides injected evictor's timeout_ms=2000.
    slow = _FakeEvictor(timeout_ms=2000, allow_cpu_fallback=True, delay_ms=150)
    assert rank_pages_for_retirement(feats, timeout_ms=25, fallback_to_cpu=False, evictor=slow) == []
    assert slow.calls[-1][1]["timeout_ms"] == 25


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("non-finite coda_kv_scorer output"),
        TimeoutError("hailo-hub timeout"),
        RuntimeError("unknown slot: coda_kv_scorer"),
        OSError("connection refused"),
    ],
)
def test_rank_pages_strict_errors_fail_closed_to_empty(exc: Exception):
    feats = [[0.0] * 32 for _ in range(32)]
    failing = _FakeEvictor(allow_cpu_fallback=True, raise_exc=exc)
    assert rank_pages_for_retirement(feats, fallback_to_cpu=False, evictor=failing) == []


def test_slot_retirement_hysteresis_preserved_with_npu_ranking():
    feats = [[0.0] * 32 for _ in range(64)]
    ev = _FakeEvictor()
    retired = rank_pages_for_retirement(feats, keep_ratio=0.25, evictor=ev)
    assert len(retired) == 48 and all(4 <= p < 56 for p in retired)

    retirer = SlotRetirement(RetirementPolicy(hold_rounds=2))
    assert retirer.observe(retired[0], 0.1, 0.1, 0.9) is Verdict.ARMED
    assert retirer.observe(retired[0], 0.1, 0.1, 0.9) is Verdict.RETIRE


@pytest.mark.parametrize(
    "corrupt_indices",
    [
        [4.9],
        [4, 4.9],
        [float("nan")],
        [True],
        [False, 5],
        None,
    ],
)
def test_rank_pages_corrupt_non_integral_indices_fail_closed(corrupt_indices):
    class _CorruptEvictor:
        def evict_features(self, *args, **kwargs):
            return _FakeMask(evicted_indices=corrupt_indices)

    feats = [[0.0] * 32 for _ in range(16)]
    assert rank_pages_for_retirement(feats, evictor=_CorruptEvictor()) == []
