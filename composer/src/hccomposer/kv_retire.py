"""3-gate hysteresis slot retirement for KV-Cheese sparse prefixes (Workbook #214).

`xkv.kv_cheese.Group` carries three learned [0,1] gates per 8-token group:
`decay` (how fast the group's contribution fades — low is expendable),
`write_gate` (how strongly it refreshes the controller state — low is
expendable) and `eviction_gate` (how hard it pushes the removal write —
high is expendable). Retiring on one round's raw values thrashes: a group
near a threshold flaps between evicted and re-prefilled, paying a full
re-prefill each time.

Each gate gets a hysteresis band: a group becomes *armed* only while all
three gates sit on their retire side, and it re-arms only when any gate
crosses its re-arm line — values inside a band keep the previous state.
The group is condemned (its physical slots released) only after
`hold_rounds` consecutive armed study rounds.

Pure and deterministic: the caller drives study rounds and supplies the
gate readings; slot bookkeeping lives with the engine's allocator.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any


class Verdict(IntEnum):
    KEEP = 0
    ARMED = 1
    RETIRE = 2


@dataclass(frozen=True, slots=True)
class GateBand:
    """One hysteresis band on a [0,1] gate signal.

    `retire` is the line crossed toward expendable; `rearm` is the line
    crossed back that disarms the group. For `higher_retires` bands the
    retire side is >=, otherwise <=; `rearm` must sit strictly on the
    keep side of `retire`, leaving a dead band that holds state.
    """

    retire: float
    rearm: float
    higher_retires: bool = True

    def __post_init__(self) -> None:
        for name, value in (("retire", self.retire), ("rearm", self.rearm)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} band edge {value} outside [0, 1]")
        if self.higher_retires and not self.rearm < self.retire:
            raise ValueError("rearm must sit below retire on a high-retires band")
        if not self.higher_retires and not self.retire < self.rearm:
            raise ValueError("retire must sit below rearm on a low-retires band")

    def on_retire_side(self, value: float) -> bool:
        return value >= self.retire if self.higher_retires else value <= self.retire

    def on_rearm_side(self, value: float) -> bool:
        return value <= self.rearm if self.higher_retires else value >= self.rearm


@dataclass(frozen=True, slots=True)
class RetirementPolicy:
    """The three KV-Cheese gate bands plus the consecutive-round latch."""

    # Low decay: the group stopped refreshing the controller's state.
    decay: GateBand = GateBand(retire=0.4, rearm=0.6, higher_retires=False)
    # Low write gate: the group barely writes its residual anymore.
    write: GateBand = GateBand(retire=0.4, rearm=0.6, higher_retires=False)
    # High eviction gate: the trained scorer wants this group gone.
    evict: GateBand = GateBand(retire=0.6, rearm=0.4, higher_retires=True)
    hold_rounds: int = 2

    def __post_init__(self) -> None:
        if self.hold_rounds < 1:
            raise ValueError("hold_rounds must be >= 1")


@dataclass(slots=True)
class _GroupState:
    armed: bool = False
    streak: int = 0


class SlotRetirement:
    """Per-session retirement tracker keyed by group id.

    The caller feeds one `observe` per group per study round and frees
    the returned RETIRE group's physical slots, then calls `drop(key)`.
    `observe` returns RETIRE once per arming streak; a group still armed
    after its slots were refused may re-earn RETIRE on a later streak.
    """

    def __init__(self, policy: RetirementPolicy | None = None) -> None:
        self.policy = policy or RetirementPolicy()
        self._groups: dict[int, _GroupState] = {}

    def observe(self, key: int, decay: float, write_gate: float, eviction_gate: float) -> Verdict:
        """Feed one study-round reading for a group; get KEEP/ARMED/RETIRE."""
        p = self.policy
        for name, value in (("decay", decay), ("write_gate", write_gate), ("eviction_gate", eviction_gate)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} gate {value} outside [0, 1]")
        state = self._groups.setdefault(key, _GroupState())
        gates = ((p.decay, decay), (p.write, write_gate), (p.evict, eviction_gate))
        if any(band.on_rearm_side(v) for band, v in gates):
            state.armed = False
            state.streak = 0
            return Verdict.KEEP
        if all(band.on_retire_side(v) for band, v in gates):
            state.armed = True
        if not state.armed:
            return Verdict.KEEP
        state.streak += 1
        if state.streak >= p.hold_rounds:
            state.streak = 0
            return Verdict.RETIRE
        return Verdict.ARMED

    def drop(self, key: int) -> None:
        """Forget a group after its slots were freed or it left the window."""
        self._groups.pop(key, None)

    def tracked(self) -> int:
        return len(self._groups)


def _load_coda_evict() -> Any | None:
    try:
        from tier2_ane import coda_evict
        return coda_evict
    except ImportError:
        sibling = Path(__file__).resolve().parents[3] / "layer-splice" / "tier2-ane"
        if sibling.is_dir():
            sibling_str = str(sibling)
            if sibling_str not in sys.path:
                sys.path.insert(0, sibling_str)
            try:
                from tier2_ane import coda_evict
                return coda_evict
            except ImportError:
                return None
        return None


def rank_pages_for_retirement(
    page_features: Any | None = None,
    *,
    keys: Any | None = None,
    queries: Any | None = None,
    keep_ratio: float = 0.25,
    keep_k: int | None = None,
    sink_pages: int = 4,
    recent_pages: int = 8,
    context_tokens: int = 32768,
    hit_streaks: Any | None = None,
    sock_path: str | Path | None = None,
    slot: str = "coda_kv_scorer",
    timeout_ms: int = 1000,
    fallback_to_cpu: bool = True,
    evictor: Any | None = None,
) -> list[int]:
    """Return non-protected cold page indices for retirement via NpuSparseKvEvictor.

    When `keys` and `queries` are supplied, uses certified Coda eviction (`evictor.evict`);
    otherwise scores precomputed `page_features` (`evictor.evict_features`). Always enforces
    caller `sink_pages`, `recent_pages`, `timeout_ms`, and `fallback_to_cpu` even on an
    injected evictor, and fails closed (`[]`) on hub errors, timeouts, or corrupt scores.
    """
    if (keys is None) != (queries is None):
        raise ValueError("keys and queries must be provided together")
    if keys is None and page_features is None:
        raise ValueError("provide either (keys, queries) or page_features")

    if evictor is not None:
        ev = evictor
    else:
        mod = _load_coda_evict()
        if mod is None:
            return []
        ev = mod.NpuSparseKvEvictor(
            sock_path=sock_path,
            slot=slot,
            timeout_ms=timeout_ms,
            sink_pages=sink_pages,
            recent_pages=recent_pages,
            allow_cpu_fallback=fallback_to_cpu,
        )

    try:
        if keys is not None:
            mask = ev.evict(
                keys,
                queries,
                keep_ratio=keep_ratio,
                keep_k=keep_k,
                context_tokens=context_tokens,
                hit_streaks=hit_streaks,
                certify=True,
                sink_pages=sink_pages,
                recent_pages=recent_pages,
                timeout_ms=timeout_ms,
                allow_cpu_fallback=fallback_to_cpu,
            )
        else:
            mask = ev.evict_features(
                page_features,
                keep_ratio=keep_ratio,
                keep_k=keep_k,
                sink_pages=sink_pages,
                recent_pages=recent_pages,
                timeout_ms=timeout_ms,
                allow_cpu_fallback=fallback_to_cpu,
            )
    except (OSError, RuntimeError, TimeoutError, ValueError):
        return []
    return [int(i) for i in mask.evicted_indices]
