"""Reactive dual-drafter arbitration (aurora-lily#140 pattern).

Two drafters of different cost/acceptance profiles — a cheap sliding-
window drafter (DFlash2 analog) and an expensive full-context MTP head
— run with the cheap one active by default. Acceptance decay past the
window edge triggers a fixed probe of the expensive drafter; whichever
measured faster locks, with a cooldown between decisions. The inactive
drafter's caller keeps its cache warm, so a handoff is free.

Pure and deterministic: no clocks, no sleeps — the caller drives steps
and supplies measurements. Ported constants are the measured defaults
from aurora-lily#140 (commits 2410635a, c7cbf36b).

deep_kv_read declares read-only access to expanded deep-layer KV slots.
Looped passes share physical weights, but each expanded layer keeps its
own KV slot. The feature changes ownership only, not arbitration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math


class DrafterKind(Enum):
    CHEAP = "cheap"          # sliding-window block-diffusion (DFlash2 analog)
    FULL = "full"            # full-context MTP head


class KVLayerAccess(Enum):
    OWNED = "owned"              # drafter-private cache: the drafter writes it
    SHARED_READ = "shared_read"  # frozen trunk KV via the KVBridge: read-only


# Bit-disjoint proposal RNG namespaces: target draws [0x0000_0000,
# 0x3FFF_FFFF], full MTP [0x4000_0000, 0x7FFF_FFFF], cheap
# [0xC000_0000, 0xFFFF_FFFF]. A drafter never allocates across its
# range boundary, so sampled draws can never alias across drafters.
RNG_NAMESPACE_MASK = 0x3FFF_FFFF
RNG_NAMESPACE_BASE = {DrafterKind.FULL: 0x4000_0000, DrafterKind.CHEAP: 0xC000_0000}


RECURRENT_STATE_DTYPE_BYTES = 4  # FP32: every recurrent (GDP-class) state cell is one float32


def guard_recurrent_state_fp32(state: bytes | memoryview | bytearray,
                               cells: int | None = None) -> memoryview:
    """Default-guard a recurrent (GDP-class) state buffer to FP32: the buffer
    must exist, hold a whole number of 4-byte float32 cells, and hold exactly
    `cells` cells when a count is given. The state comes back as a read-write
    memoryview over the caller's buffer — no copy — because a ported recurrent
    model that hands over fp16/bf16 state bytes is a silent precision loss,
    not a rounding difference. A caller with real FP32 state passes through
    untouched."""
    view = memoryview(state)
    if not len(view) or len(view) % RECURRENT_STATE_DTYPE_BYTES:
        raise ValueError(
            f"recurrent state must be non-empty FP32 (4-byte) cells, got {len(view)} bytes")
    if cells is not None and len(view) // RECURRENT_STATE_DTYPE_BYTES != cells:
        raise ValueError(
            f"recurrent state holds {len(view) // RECURRENT_STATE_DTYPE_BYTES} cells, expected {cells!r}")
    return view


@dataclass(frozen=True)
class HybridDrafterConfig:
    window_edge_pos: int = 2048
    ewma_decay: float = 0.88
    trigger_acc_per_step: float = 1.35
    min_decide_steps: int = 8
    probe_steps: int = 6
    lock_win_frac: float = 0.03
    cooldown_steps: int = 24
    depth_trigger_frac: float = 0.65
    # deep_kv_read: expanded layers at or above deep_kv_floor are served
    # read-only from the frozen trunk through the rank-64 KVBridge instead
    # of a drafter-private cache. loop_* describe the trunk's looped block
    # in expanded-layer terms (GGUF loop.start/loop.end/loop.count): every
    # zero means no loop. All fields are ignored while deep_kv_read is off.
    deep_kv_read: bool = False
    deep_kv_floor: int = 0
    loop_start: int = 0
    loop_end: int = 0
    loop_count: int = 0

    def trigger_threshold(self, max_drafts: int = 4) -> float:
        """Depth-scaled trigger: min(1.35, 0.65 * max_drafts) — a 1-draft
        request at 100% acceptance can never spuriously probe."""
        return min(self.trigger_acc_per_step, self.depth_trigger_frac * max_drafts)


@dataclass
class AdaptiveDepth:
    """Per-drafter depth controller, reset wholesale on handoff."""

    max_drafts: int
    enabled: bool = True
    depth: int = 1
    latency_ewma: float = 0.0
    acceptance_ewma: float = 0.0

    def reset_for_drafter_switch(self) -> None:
        """Full reset so the previous drafter's low-acceptance stretch
        cannot bias the new drafter's initial probe depth."""
        fresh = AdaptiveDepth(self.max_drafts, self.enabled)
        self.depth = fresh.depth
        self.latency_ewma = fresh.latency_ewma
        self.acceptance_ewma = fresh.acceptance_ewma


@dataclass
class StepObservation:
    """What one neural step produced."""

    pos: int                       # context position after the step
    accepted: int                  # drafts accepted this step
    drafted: int                   # drafts proposed this step
    active_tok_s: float            # active drafter's measured throughput
    inactive_tok_s: float          # inactive drafter's last measured throughput


@dataclass
class Decision:
    active: DrafterKind
    switched: bool
    probing: bool
    rng_slots: tuple[int, ...] = field(default_factory=tuple)


@dataclass
class _Probe:
    remaining: int
    samples_active: list[float]
    samples_candidate: list[float]


class HybridDrafterRouter:
    """Arbitrates between the cheap and full drafters."""

    def __init__(self, cfg: HybridDrafterConfig | None = None, max_drafts: int = 4) -> None:
        self.cfg = cfg or HybridDrafterConfig()
        self.max_drafts = max_drafts
        self.active = DrafterKind.CHEAP
        self.pos = 0
        self.acceptance_ewma: float | None = None
        self.steps_since_decision = 0
        self.decided_once = False
        self.probe: _Probe | None = None
        self.depth = AdaptiveDepth(max_drafts)
        self.rng_counters: dict[DrafterKind, int] = {
            DrafterKind.CHEAP: 0,
            DrafterKind.FULL: 0,
        }
        self._validate_kv_feature()

    @property
    def is_looped(self) -> bool:
        """The trunk re-runs physical layers [loop_start, loop_end) loop_count
        times; an elastic-depth model reports loop_count <= 1 and maps
        expanded layers to themselves."""
        return self.cfg.loop_count > 1 and self.cfg.loop_end > self.cfg.loop_start

    def folded_loop_gates(self) -> tuple[int, int, int]:
        """The loop-gate metadata with the gate constant-folded: a trunk that
        is not looped reports `(0, 0, 0)` even if a caller passed stray
        half-specified geometry — the config validator already refuses
        complete-but-invalid geometry, and this folds the incomplete kind so
        downstream consumers never branch on a gate that is provably off. A
        looped trunk returns its geometry unchanged."""
        if self.is_looped:
            return (self.cfg.loop_start, self.cfg.loop_end, self.cfg.loop_count)
        return (0, 0, 0)

    def _validate_kv_feature(self) -> None:
        cfg = self.cfg
        for name in ("deep_kv_floor", "loop_start", "loop_end", "loop_count"):
            if type(getattr(cfg, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if any((cfg.loop_start, cfg.loop_end, cfg.loop_count)) and not (
            cfg.loop_start < cfg.loop_end and cfg.loop_count >= 1
        ):
            raise ValueError("incomplete loop geometry: needs loop_start < loop_end and loop_count >= 1")
        if cfg.deep_kv_floor < 0:
            raise ValueError(f"deep_kv_floor must be >= 0, got {cfg.deep_kv_floor!r}")
        for name in ("loop_start", "loop_end", "loop_count"):
            if getattr(cfg, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(cfg, name)!r}")
        if cfg.loop_end and cfg.loop_start >= cfg.loop_end:
            raise ValueError("loop geometry needs loop_start < loop_end, "
                             f"got {cfg.loop_start!r} >= {cfg.loop_end!r}")

    def physical_layer(self, expanded: int) -> int:
        """Physical weight/expert layer, never a KV-cache address."""
        cfg = self.cfg
        if expanded < 0:
            raise ValueError(f"expanded layer must be >= 0, got {expanded!r}")
        if not self.is_looped or expanded < cfg.loop_start:
            return expanded
        block = cfg.loop_end - cfg.loop_start
        hi = cfg.loop_end + (cfg.loop_count - 1) * block
        if expanded >= hi:
            return expanded - (cfg.loop_count - 1) * block
        return cfg.loop_start + (expanded - cfg.loop_start) % block

    def kv_slot(self, expanded: int) -> int:
        if type(expanded) is not int or expanded < 0:
            raise ValueError("expanded layer must be a nonnegative integer")
        return expanded

    def kv_access(self, expanded: int) -> KVLayerAccess:
        """Who owns expanded layer `expanded`'s KV under deep_kv_read."""
        self.kv_slot(expanded)
        if self.cfg.deep_kv_read and expanded >= self.cfg.deep_kv_floor:
            return KVLayerAccess.SHARED_READ
        return KVLayerAccess.OWNED

    def kv_plan(self, n_layers: int) -> list[KVLayerAccess]:
        """The access mode of every expanded layer, in order."""
        if type(n_layers) is not int or n_layers <= 0:
            raise ValueError("n_layers must be a positive integer")
        cfg = self.cfg
        if cfg.loop_end + max(0, cfg.loop_count - 1) * (cfg.loop_end - cfg.loop_start) > n_layers:
            raise ValueError("expanded loop block exceeds n_layers")
        return [self.kv_access(e) for e in range(n_layers)]

    def writable_layers(self, n_layers: int) -> list[int]:
        """The expanded layers a drafter may write. SHARED_READ layers are
        excluded — a drafter write into the trunk's shared loop KV poisons
        every later pass's deep attention."""
        return [e for e, a in enumerate(self.kv_plan(n_layers)) if a is KVLayerAccess.OWNED]

    def assert_draft_write(self, expanded: int) -> None:
        """Fail loudly before a drafter write lands in the shared deep cache."""
        if self.kv_access(expanded) is KVLayerAccess.SHARED_READ:
            raise ValueError(f"expanded layer {expanded} is a frozen-trunk read "
                             "(deep_kv_read): drafter writes are refused")

    def allocate_rng_slots(self, drafter: DrafterKind, count: int) -> tuple[int, ...]:
        base = RNG_NAMESPACE_BASE[drafter]
        slots = []
        for _ in range(count):
            self.rng_counters[drafter] = (self.rng_counters[drafter] + 1) & RNG_NAMESPACE_MASK
            slots.append(base | self.rng_counters[drafter])
        return tuple(slots)

    def _ewma_update(self, accepted_per_step: float) -> float:
        if self.acceptance_ewma is None:
            self.acceptance_ewma = accepted_per_step
        else:
            d = self.cfg.ewma_decay
            self.acceptance_ewma = d * self.acceptance_ewma + (1 - d) * accepted_per_step
        return self.acceptance_ewma

    def step(self, obs: StepObservation) -> Decision:
        self.pos = obs.pos
        self.steps_since_decision += 1
        switched = False

        if self.probe is not None:
            # shadow-mode probe: the candidate's throughput is being sampled;
            # the active drafter keeps working (its cache stays warm upstream)
            self.probe.samples_active.append(obs.active_tok_s)
            self.probe.samples_candidate.append(obs.inactive_tok_s)
            self.probe.remaining -= 1
            if self.probe.remaining > 0:
                return Decision(self.active, False, True)
            candidate = DrafterKind.FULL if self.active is DrafterKind.CHEAP else DrafterKind.CHEAP
            mean_active = sum(self.probe.samples_active) / len(self.probe.samples_active)
            mean_cand = sum(self.probe.samples_candidate) / len(self.probe.samples_candidate)
            self.probe = None
            self.steps_since_decision = 0
            self.decided_once = True
            if mean_cand >= mean_active * (1 + self.cfg.lock_win_frac):
                self._handoff(candidate)
                switched = True
            return Decision(self.active, switched, probing=False)

        in_window = self.pos <= self.cfg.window_edge_pos
        acc_per_step = obs.accepted / max(obs.drafted, 1)
        self._ewma_update(acc_per_step)
        threshold = self.cfg.trigger_threshold(self.max_drafts)
        # the cooldown gates RE-decisions; the first decision only
        # waits for the decide-window
        cooled = not self.decided_once or self.steps_since_decision > self.cfg.cooldown_steps
        if (self.acceptance_ewma is not None
                and not in_window
                and cooled
                and self.steps_since_decision >= self.cfg.min_decide_steps
                and self.acceptance_ewma < threshold):
            self.probe = _Probe(self.cfg.probe_steps, [], [])
            self.steps_since_decision = 0
            self.decided_once = True
        return Decision(self.active, False, self.probe is not None)

    def _handoff(self, target: DrafterKind) -> None:
        self.active = target
        self.depth.reset_for_drafter_switch()
        self.acceptance_ewma = None
        self.probe = None


def _prune_candidates_fallback(candidates: list, keep_k: int) -> list:
    """Pure-Python parent-closure top-K fallback when no NPU pruner is installed."""
    if keep_k < 0:
        raise ValueError(f"keep_k must be >= 0, got {keep_k}")
    if not candidates or keep_k == 0:
        return []
    id_to_idx: dict[int, int] = {}
    for idx, c in enumerate(candidates):
        bid = getattr(c, "branch_id", idx)
        if bid in id_to_idx:
            raise ValueError(f"duplicate branch_id in candidate tree: {bid}")
        id_to_idx[bid] = idx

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
            pid = getattr(candidates[cur], "parent_id", None)
            cur = id_to_idx.get(pid) if pid is not None else None
        chain.reverse()
        chains.append(chain)

    def _priority(idx: int) -> tuple[int, float, int, int]:
        c = candidates[idx]
        score = float(getattr(c, "log_prob", 0.0)) + float(getattr(c, "parent_score", 0.0))
        depth = int(getattr(c, "depth", 0))
        bid = int(getattr(c, "branch_id", idx))
        if not math.isfinite(score):
            return (1, 0.0, depth, bid)
        return (0, -score, depth, bid)

    selected: set[int] = set(range(len(candidates))) if keep_k >= len(candidates) else set()
    if not selected:
        for idx in sorted(range(len(candidates)), key=_priority):
            missing = [anc for anc in chains[idx] if anc not in selected]
            if len(selected) + len(missing) <= keep_k:
                selected.update(missing)
                if len(selected) == keep_k:
                    break
    return [candidates[idx] for idx in sorted(selected, key=lambda i: (len(chains[i]), _priority(i)))]


def prune_draft_tree(
    candidates,
    keep_k: int = 8,
    pruner=None,
    *,
    context_entropy: float = 1.0,
    accept_ema: float = 0.5,
) -> list:
    """Prune speculative draft-tree candidates to top-`keep_k` preserving parent connectivity.

    Delegates to `pruner` (e.g. `NpuDraftTreePruner`) when supplied; otherwise
    uses `tier2_ane.tree_pruner.NpuDraftTreePruner` if available, falling back
    to deterministic pure-Python parent-closure scoring.
    """
    items = list(candidates)
    if keep_k < 0:
        raise ValueError(f"keep_k must be >= 0, got {keep_k}")
    if not items or keep_k == 0:
        return []

    active_pruner = pruner
    if active_pruner is None:
        try:
            from tier2_ane.tree_pruner import CandidateBranch, NpuDraftTreePruner
        except ImportError:
            return _prune_candidates_fallback(items, keep_k)
        if all(isinstance(c, CandidateBranch) for c in items):
            active_pruner = NpuDraftTreePruner(keep_k=keep_k)
        else:
            return _prune_candidates_fallback(items, keep_k)

    if hasattr(active_pruner, "prune"):
        res = active_pruner.prune(
            items, keep_k=keep_k, context_entropy=context_entropy, accept_ema=accept_ema,
        )
        return list(res.kept) if hasattr(res, "kept") else list(res)
    return list(active_pruner(items, keep_k))
