"""Invention #5: Mid-stream degeneration auto-recovery wired to tier2_temporal_arbiter.hef.

Feeds strictly causal [1, 1, 8, 64] NHWC temporal frames into the live Hailo-10H
`tier2_temporal_arbiter` slot via HailoHubClient, applies stateful hysteresis with
request-boundary isolation, enforces a 0-ULP greedy safety guard, fails open to a
CPU heuristic when the NPU hub is unavailable, and maps decisions into NeuralSplice's
SHM seqlock advisory fields.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np

from .hailo import HailoHubClient, hailo_hub_available
from .shm_bridge import (
    TIER2_ACTION_ADJUST_SAMPLING,
    TIER2_ACTION_ANCHOR_CHECKPOINT,
    TIER2_ACTION_DISABLE_SPEC,
    TIER2_ACTION_ESCALATE_PRECISION,
    TIER2_ACTION_NONE,
    TIER2_BACKEND_CPU_REF,
    TIER2_BACKEND_HAILO_10H_USB,
    TIER2_FEATURE_DIM,
    TIER2_ROUTE_FALLBACK_MONOLITH,
    TIER2_ROUTE_KEEP_CURRENT,
    Tier2Advisory,
)

ARBITER_SLOT = "tier2_temporal_arbiter"
ARBITER_FRAMES = 8
ARBITER_FEAT_DIM = 64
ARBITER_OUT_DIM = 16
ARBITER_INPUT_BYTES = ARBITER_FRAMES * ARBITER_FEAT_DIM * 4
ARBITER_OUTPUT_BYTES = ARBITER_OUT_DIM * 4
ARBITER_DRAFTERS = ("dflash2", "mtp", "ngram")
ARBITER_WIDTHS = (0, 1, 2, 4, 8)
ARBITER_KV_MODES = ("keep", "coda_sparse", "xkv_offload", "dual_quant")


class RecoveryAction(IntEnum):
    """Escalating mid-stream recovery actions ordered by invasiveness."""

    NONE = 0
    DISABLE_SPEC = 1
    NUDGE_PENALTY = 2
    STAIRCUT_EARLY_EXIT = 3
    FAILOVER_FLAGSHIP = 4


_SHM_ACTION_MAP = {
    RecoveryAction.NONE: TIER2_ACTION_NONE,
    RecoveryAction.DISABLE_SPEC: TIER2_ACTION_DISABLE_SPEC,
    RecoveryAction.NUDGE_PENALTY: TIER2_ACTION_ADJUST_SAMPLING,
    RecoveryAction.STAIRCUT_EARLY_EXIT: TIER2_ACTION_ANCHOR_CHECKPOINT,
    RecoveryAction.FAILOVER_FLAGSHIP: TIER2_ACTION_ESCALATE_PRECISION,
}


def _sigmoid(x: float) -> float:
    clamped = max(-40.0, min(40.0, float(x)))
    return 1.0 / (1.0 + math.exp(-clamped))


@dataclass(frozen=True)
class StreamHealthSnapshot:
    """Strictly causal pre-step telemetry snapshot for one decode decision step."""

    step: int
    features: tuple[float, ...]
    recent_tokens: tuple[int, ...] = ()
    misses: int = 0
    recurrence: int = 0
    kv_occupancy: float | None = None
    prev_step_lost: bool = False
    draft_k: int | None = None
    temperature: float = 0.0
    greedy: bool | None = None
    request_id: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.step, bool) or not isinstance(self.step, int) or self.step < 0:
            raise ValueError(f"step must be a non-negative int, got {self.step!r}")
        feats = tuple(float(v) for v in self.features)
        if len(feats) != TIER2_FEATURE_DIM:
            raise ValueError(f"features must have length {TIER2_FEATURE_DIM}, got {len(feats)}")
        if not all(math.isfinite(v) for v in feats):
            raise ValueError("features must contain only finite floats")
        object.__setattr__(self, "features", feats)

        toks = tuple(int(tok) for tok in self.recent_tokens)
        object.__setattr__(self, "recent_tokens", toks)

        if self.misses < 0 or self.recurrence < 0:
            raise ValueError("misses and recurrence must be non-negative")

        kv = feats[0] if self.kv_occupancy is None else float(self.kv_occupancy)
        if not math.isfinite(kv):
            raise ValueError("kv_occupancy must be finite")
        object.__setattr__(self, "kv_occupancy", kv)

        dk = max(0, round(feats[1])) if self.draft_k is None else int(self.draft_k)
        if dk < 0:
            raise ValueError("draft_k must be non-negative")
        object.__setattr__(self, "draft_k", dk)

        temp = float(self.temperature)
        if not math.isfinite(temp) or temp < 0.0:
            raise ValueError(f"temperature must be finite and >= 0, got {self.temperature!r}")
        object.__setattr__(self, "temperature", temp)

        if temp == 0.0 and self.greedy is False:
            raise ValueError("temperature == 0.0 requires greedy=True for 0-ULP safety")
        resolved_greedy = bool(temp == 0.0 or self.greedy is True)
        object.__setattr__(self, "greedy", resolved_greedy)

        # Strictly causal: step 0 cannot carry a prior step loss.
        object.__setattr__(self, "prev_step_lost", False if self.step == 0 else bool(self.prev_step_lost))

    @classmethod
    def from_trajectory(
        cls,
        trace: Any,
        step: int,
        *,
        temperature: float = 0.0,
        greedy: bool | None = None,
        request_id: str | None = None,
    ) -> StreamHealthSnapshot:
        """Build a strictly causal snapshot from a recorded Trajectory at `step`."""
        offset = int(trace.offsets[step])
        if offset > 0:
            start = max(0, offset - ARBITER_FRAMES)
            recent = tuple(int(tok) for tok in trace.tokens[start:offset])
        elif len(trace.tokens) > 0:
            recent = (int(trace.tokens[0]),)
        else:
            recent = ()
        misses, recurrence = trace.prefix[step]
        prev_lost = bool(trace.step_loses[step - 1] > 0.5) if (step > 0 and trace.step_loses is not None) else False
        return cls(
            step=step,
            features=tuple(float(v) for v in trace.features[step]),
            recent_tokens=recent,
            misses=int(misses),
            recurrence=int(recurrence),
            kv_occupancy=float(trace.kv_occupancy[step]),
            prev_step_lost=prev_lost,
            temperature=temperature,
            greedy=greedy,
            request_id=request_id if request_id is not None else getattr(trace, "name", None),
        )


@dataclass(frozen=True)
class ArbiterOutputs:
    """Decoded 16-channel output vector from tier2_temporal_arbiter.hef (or CPU fallback)."""

    logits: tuple[float, ...]
    hazard_h8: float
    hazard_h16: float
    hazard_loop: float
    hazard_veto: float
    prob_h8: float
    prob_h16: float
    prob_loop: float
    prob_veto: float
    recommended_drafter: str
    recommended_width: int
    recommended_kv_mode: str
    from_npu: bool
    infer_us: int = 0


def parse_arbiter_outputs(
    raw: bytes | np.ndarray | Sequence[float],
    *,
    infer_us: int = 0,
    from_npu: bool = True,
) -> ArbiterOutputs:
    """Validate and unpack the 16 float32 logits emitted by tier2_temporal_arbiter."""
    if isinstance(raw, (bytes, bytearray, memoryview)):
        if len(raw) != ARBITER_OUTPUT_BYTES:
            raise ValueError(f"expected {ARBITER_OUTPUT_BYTES} arbiter bytes, got {len(raw)}")
        vec = np.frombuffer(raw, dtype="<f4")
    else:
        vec = np.asarray(raw, dtype=np.float32).reshape(-1)
        if vec.size != ARBITER_OUT_DIM:
            raise ValueError(f"expected {ARBITER_OUT_DIM} arbiter logits, got {vec.size}")
    if not np.isfinite(vec).all():
        raise ValueError("non-finite arbiter logits")

    logits = tuple(float(v) for v in vec)
    h8, h16, hloop, hveto = logits[8], logits[9], logits[10], logits[11]
    return ArbiterOutputs(
        logits=logits,
        hazard_h8=h8,
        hazard_h16=h16,
        hazard_loop=hloop,
        hazard_veto=hveto,
        prob_h8=_sigmoid(h8),
        prob_h16=_sigmoid(h16),
        prob_loop=_sigmoid(hloop),
        prob_veto=_sigmoid(hveto),
        recommended_drafter=ARBITER_DRAFTERS[int(np.argmax(vec[0:3]))],
        recommended_width=ARBITER_WIDTHS[int(np.argmax(vec[3:8]))],
        recommended_kv_mode=ARBITER_KV_MODES[int(np.argmax(vec[12:16]))],
        from_npu=from_npu,
        infer_us=int(infer_us),
    )


class CausalWindowTracker:
    """Builds strictly causal [1, 1, 8, 64] NHWC frames matching hailo_policy._featurize_arbiter_frames."""

    def __init__(self) -> None:
        self._count: int = 0
        self._mean = np.zeros(TIER2_FEATURE_DIM, dtype=np.float64)
        self._m2 = np.zeros(TIER2_FEATURE_DIM, dtype=np.float64)
        self._window: deque[np.ndarray] = deque(maxlen=ARBITER_FRAMES)

    def reset(self) -> None:
        self._count = 0
        self._mean.fill(0.0)
        self._m2.fill(0.0)
        self._window.clear()

    def push(self, snapshot: StreamHealthSnapshot) -> np.ndarray:
        """Advance causal prefix statistics and return one C-contiguous [1, 1, 8, 64] float32 frame."""
        feat = np.asarray(snapshot.features, dtype=np.float32)
        feat64 = feat.astype(np.float64)
        self._count += 1
        delta = feat64 - self._mean
        self._mean += delta / float(self._count)
        self._m2 += delta * (feat64 - self._mean)
        self._window.append(feat)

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

        tok_win = _pad_causal_tokens(snapshot.recent_tokens)
        misses_norm = min(1.0, float(snapshot.misses) / 8.0)
        rec_norm = min(1.0, float(snapshot.recurrence) / 8.0)
        kv_occ = float(snapshot.kv_occupancy if snapshot.kv_occupancy is not None else feat[0])
        prev_loses = 1.0 if snapshot.prev_step_lost else 0.0

        for k in range(ARBITER_FRAMES):
            frame[k, 32 + (tok_win[k] % 24)] = 1.0
            frame[k, 56] = misses_norm
            frame[k, 57] = rec_norm
            frame[k, 58] = kv_occ
            frame[k, 59] = float(k) / float(ARBITER_FRAMES - 1)
            frame[k, 60] = float(feat[2])
            frame[k, 61] = float(feat[4])
            frame[k, 62] = prev_loses
            frame[k, 63] = 1.0

        return np.ascontiguousarray(frame.reshape(1, 1, ARBITER_FRAMES, ARBITER_FEAT_DIM), dtype=np.float32)


def _pad_causal_tokens(recent_tokens: tuple[int, ...]) -> tuple[int, ...]:
    if not recent_tokens:
        return (0,) * ARBITER_FRAMES
    tail = recent_tokens[-ARBITER_FRAMES:]
    if len(tail) < ARBITER_FRAMES:
        return (tail[0],) * (ARBITER_FRAMES - len(tail)) + tail
    return tail


@dataclass(frozen=True)
class WatchdogConfig:
    """Thresholds, hysteresis streaks, and 0-ULP greedy safety guard policy."""

    slot: str = ARBITER_SLOT
    timeout_ms: int = 50
    min_streak: int = 2
    nudge_streak: int = 3
    early_exit_streak: int = 5
    failover_streak: int = 7
    h8_logit_threshold: float = 0.50
    h16_logit_threshold: float = 0.40
    loop_logit_threshold: float = 0.65
    corroborated_loop_logit: float = 0.0
    veto_logit_threshold: float = 0.35
    acute_h8_logit: float = 2.0
    min_recurrence_corroborate: int = 4
    min_misses_corroborate: int = 6
    max_accept_ema_spec_collapse: float = 0.22
    repeat_penalty_delta: float = 0.15
    frequency_penalty_delta: float = 0.10
    allow_greedy_abort: bool = False
    advisory_ttl_steps: int = 8

    def __post_init__(self) -> None:
        if self.timeout_ms <= 0:
            raise ValueError("timeout_ms must be positive")
        if self.min_streak < 1:
            raise ValueError("min_streak must be >= 1")
        if not (self.min_streak <= self.nudge_streak <= self.early_exit_streak <= self.failover_streak):
            raise ValueError("streak thresholds must satisfy min_streak <= nudge <= early_exit <= failover")
        if self.advisory_ttl_steps < 1:
            raise ValueError("advisory_ttl_steps must be >= 1")


@dataclass(frozen=True)
class RecoveryEvent:
    """Structured event logged on recovery action activation, transition, or hub fallback."""

    timestamp_ns: int
    request_id: str | None
    step: int
    action: RecoveryAction
    previous_action: RecoveryAction
    streak: int
    hazard_score: float
    reason: str
    greedy: bool
    greedy_clamped: bool
    fallback_used: bool
    infer_us: int


@dataclass(frozen=True)
class RecoveryDecision:
    """Per-step watchdog decision with SHM advisory export."""

    step: int
    action: RecoveryAction
    hazard_score: float
    streak: int
    spec_streak: int
    loop_streak: int
    reason: str
    greedy: bool
    greedy_clamped: bool
    repeat_penalty_delta: float
    frequency_penalty_delta: float
    arbiter: ArbiterOutputs
    fallback_used: bool
    fallback_error: str | None = None
    request_id: str | None = None
    advisory_ttl_steps: int = 8

    def to_advisory_flags(self) -> dict[str, Any]:
        """Map this decision cleanly into NeuralSplice SHM seqlock advisory fields."""
        shm_action = _SHM_ACTION_MAP[self.action]
        phase_route = (
            TIER2_ROUTE_FALLBACK_MONOLITH
            if self.action == RecoveryAction.FAILOVER_FLAGSHIP
            else TIER2_ROUTE_KEEP_CURRENT
        )
        backend_kind = TIER2_BACKEND_CPU_REF if self.fallback_used else TIER2_BACKEND_HAILO_10H_USB
        return {
            "issued_step": self.step,
            "valid_until_step": self.step + self.advisory_ttl_steps,
            "ane_exec_us": float(self.arbiter.infer_us),
            "proactive_spiral_prob": float(self.hazard_score),
            "spiral_prob_h8": float(self.arbiter.prob_h8),
            "spiral_prob_h16": float(self.arbiter.prob_h16),
            "preemptive_action": int(shm_action),
            "recommended_phase_route": int(phase_route),
            "route_confidence": float(self.hazard_score),
            "backend_kind": int(backend_kind),
            "action": self.action.name,
            "disable_spec": self.action == RecoveryAction.DISABLE_SPEC,
            "nudge_penalty": self.action == RecoveryAction.NUDGE_PENALTY,
            "staircut_early_exit": self.action == RecoveryAction.STAIRCUT_EARLY_EXIT,
            "failover_flagship": self.action == RecoveryAction.FAILOVER_FLAGSHIP,
            "repeat_penalty_delta": float(self.repeat_penalty_delta),
            "frequency_penalty_delta": float(self.frequency_penalty_delta),
            "recommended_drafter": self.arbiter.recommended_drafter,
            "recommended_width": int(self.arbiter.recommended_width),
            "recommended_kv_mode": self.arbiter.recommended_kv_mode,
            "greedy": self.greedy,
            "greedy_clamped": self.greedy_clamped,
            "fallback_used": self.fallback_used,
        }

    def to_tier2_advisory(
        self,
        *,
        issued_timestamp_ns: int | None = None,
        worker_alive_epoch: int = 1,
        recommended_moe_k: int = 8,
    ) -> Tier2Advisory:
        """Build a Tier2Advisory struct ready for Tier2ShmClient.publish_advisory."""
        flags = self.to_advisory_flags()
        return Tier2Advisory(
            issued_step=flags["issued_step"],
            valid_until_step=flags["valid_until_step"],
            issued_timestamp_ns=time.monotonic_ns() if issued_timestamp_ns is None else int(issued_timestamp_ns),
            ane_exec_us=flags["ane_exec_us"],
            proactive_spiral_prob=flags["proactive_spiral_prob"],
            spiral_prob_h8=flags["spiral_prob_h8"],
            spiral_prob_h16=flags["spiral_prob_h16"],
            preemptive_action=flags["preemptive_action"],
            recommended_moe_k=int(recommended_moe_k),
            eq4_rescale_enabled=False,
            eq4_alpha_hint=1.0,
            moe_difficulty_score=float(self.hazard_score),
            recommended_phase_route=flags["recommended_phase_route"],
            route_confidence=flags["route_confidence"],
            backend_kind=flags["backend_kind"],
            worker_alive_epoch=int(worker_alive_epoch),
        )


def _cpu_heuristic_arbiter(snapshot: StreamHealthSnapshot) -> ArbiterOutputs:
    """Fail-open CPU arbiter heuristic using strictly causal pre-step telemetry."""
    acc = snapshot.features[2]
    ent = snapshot.features[4]
    kv_occ = float(snapshot.kv_occupancy if snapshot.kv_occupancy is not None else snapshot.features[0])
    rec = float(snapshot.recurrence)
    misses = float(snapshot.misses)
    loses = 1.0 if snapshot.prev_step_lost else 0.0

    y = np.zeros(ARBITER_OUT_DIM, dtype=np.float32)
    y[0] = 2.0 * acc - 0.5 * ent
    y[1] = 1.0 - abs(acc - 0.5) + 0.3 * ent
    y[2] = 0.6 * (rec / 8.0) + 0.4 * (1.0 - ent / 6.0)
    y[3] = 1.5 * loses + 0.8 * (misses / 8.0) - acc
    y[4] = 0.8 * (1.0 - abs(acc - 0.25))
    y[5] = 0.9 * (1.0 - abs(acc - 0.50))
    y[6] = 1.2 * acc - 0.4 * loses
    y[7] = 1.6 * max(0.0, acc - 0.65) - 0.8 * loses
    y[8] = 1.5 if rec >= 6.0 else -1.5
    y[9] = 1.0 if rec >= 4.0 else -1.5
    y[10] = 2.0 * (rec / 8.0) - 0.5
    y[11] = 1.5 * (misses / 8.0) + 0.8 * loses - 0.5
    y[12] = 1.0 - kv_occ
    y[13] = 1.8 * kv_occ - 0.4
    y[14] = 1.2 * max(0.0, kv_occ - 0.5)
    y[15] = 0.8 * max(0.0, kv_occ - 0.3) + 0.4 * (1.0 - acc)
    return parse_arbiter_outputs(y, infer_us=0, from_npu=False)


def _assess_hazards(
    snapshot: StreamHealthSnapshot,
    arbiter: ArbiterOutputs,
    cfg: WatchdogConfig,
) -> tuple[bool, bool, bool, float]:
    """Pure hazard classification returning (spec_hazard, loop_hazard, acute_spiral, hazard_score)."""
    draft_k = int(snapshot.draft_k or 0)
    accept_ema = snapshot.features[2]

    spec_hazard = draft_k > 0 and (
        (arbiter.hazard_veto >= cfg.veto_logit_threshold and (snapshot.misses >= 4 or arbiter.recommended_width == 0))
        or arbiter.hazard_veto >= cfg.veto_logit_threshold + 0.45
        or (snapshot.misses >= cfg.min_misses_corroborate and accept_ema <= cfg.max_accept_ema_spec_collapse)
    )
    loop_hazard = (
        arbiter.hazard_h8 >= cfg.h8_logit_threshold
        or arbiter.hazard_h16 >= cfg.h16_logit_threshold
        or arbiter.hazard_loop >= cfg.loop_logit_threshold
        or (
            arbiter.hazard_loop >= cfg.corroborated_loop_logit
            and snapshot.recurrence >= cfg.min_recurrence_corroborate
        )
    )
    acute_spiral = arbiter.hazard_h8 >= cfg.acute_h8_logit or (
        arbiter.hazard_h8 >= cfg.h8_logit_threshold
        and arbiter.hazard_loop >= cfg.loop_logit_threshold
        and snapshot.recurrence >= cfg.min_recurrence_corroborate
    )

    causal_score = max(
        min(1.0, snapshot.recurrence / 8.0) if loop_hazard else 0.0,
        min(1.0, snapshot.misses / 8.0) if spec_hazard else 0.0,
    )
    hazard_score = max(arbiter.prob_h8, arbiter.prob_h16, arbiter.prob_loop, arbiter.prob_veto, causal_score)
    return spec_hazard, loop_hazard, acute_spiral, float(min(1.0, max(0.0, hazard_score)))


def _select_recovery_action(
    *,
    snapshot: StreamHealthSnapshot,
    cfg: WatchdogConfig,
    spec_streak: int,
    loop_streak: int,
    hazard_streak: int,
    acute_spiral: bool,
    fallback_used: bool,
) -> tuple[RecoveryAction, bool, float, float, str]:
    """Pure escalation + 0-ULP greedy safety guard."""
    prefix = "cpu_fallback" if fallback_used else "npu"
    if hazard_streak < cfg.min_streak:
        return RecoveryAction.NONE, False, 0.0, 0.0, "ok"

    draft_k = int(snapshot.draft_k or 0)
    if loop_streak >= cfg.min_streak:
        if loop_streak >= cfg.failover_streak or acute_spiral:
            raw_action = RecoveryAction.FAILOVER_FLAGSHIP
            reason = f"{prefix}_failover_flagship"
        elif loop_streak >= cfg.early_exit_streak:
            raw_action = RecoveryAction.STAIRCUT_EARLY_EXIT
            reason = f"{prefix}_staircut_early_exit"
        elif loop_streak >= cfg.nudge_streak:
            raw_action = RecoveryAction.NUDGE_PENALTY
            reason = f"{prefix}_nudge_penalty"
        else:
            raw_action = RecoveryAction.DISABLE_SPEC if draft_k > 0 else RecoveryAction.NUDGE_PENALTY
            reason = f"{prefix}_disable_spec" if draft_k > 0 else f"{prefix}_nudge_penalty"
    elif spec_streak >= cfg.min_streak and draft_k > 0:
        raw_action = RecoveryAction.DISABLE_SPEC
        reason = f"{prefix}_spec_veto"
    else:
        return RecoveryAction.NONE, False, 0.0, 0.0, "ok"

    # 0-ULP Greedy Safety Guard: NEVER mutate sampling distribution on greedy streams;
    # only emit parity-preserving DISABLE_SPEC unless allow_greedy_abort is explicitly armed.
    if snapshot.greedy:
        if raw_action == RecoveryAction.NUDGE_PENALTY:
            clamped = RecoveryAction.DISABLE_SPEC if draft_k > 0 else RecoveryAction.NONE
            return clamped, True, 0.0, 0.0, f"{reason}:greedy_clamped"
        if raw_action in (RecoveryAction.STAIRCUT_EARLY_EXIT, RecoveryAction.FAILOVER_FLAGSHIP):
            if not cfg.allow_greedy_abort:
                clamped = RecoveryAction.DISABLE_SPEC if draft_k > 0 else RecoveryAction.NONE
                return clamped, True, 0.0, 0.0, f"{reason}:greedy_clamped"
            return raw_action, False, 0.0, 0.0, reason
        return raw_action, False, 0.0, 0.0, reason

    if raw_action == RecoveryAction.NUDGE_PENALTY:
        return raw_action, False, cfg.repeat_penalty_delta, cfg.frequency_penalty_delta, reason
    return raw_action, False, 0.0, 0.0, reason


class NpuDegenerationWatchdog:
    """Stateful mid-stream degeneration watchdog backed by tier2_temporal_arbiter.hef."""

    def __init__(
        self,
        client: Any | None = None,
        *,
        hub_sock: str | Path | None = None,
        config: WatchdogConfig | None = None,
    ) -> None:
        self.config = config or WatchdogConfig()
        if client is not None:
            self._client = client
        elif hub_sock is not None:
            self._client = HailoHubClient(hub_sock, timeout_ms=self.config.timeout_ms)
        elif hailo_hub_available():
            self._client = HailoHubClient(timeout_ms=self.config.timeout_ms)
        else:
            self._client = None

        self._tracker = CausalWindowTracker()
        self._active_request_id: str | None = None
        self._last_step: int | None = None
        self._hazard_streak = 0
        self._spec_streak = 0
        self._loop_streak = 0
        self._last_action = RecoveryAction.NONE
        self._last_decision: RecoveryDecision | None = None
        self._events: list[RecoveryEvent] = []

    @property
    def events(self) -> tuple[RecoveryEvent, ...]:
        return tuple(self._events)

    def clear_events(self) -> None:
        self._events.clear()

    def reset(self, request_id: str | None = None) -> None:
        """Clear causal window, hysteresis streaks, and cached decision on request boundary."""
        self._tracker.reset()
        self._active_request_id = request_id
        self._last_step = None
        self._hazard_streak = 0
        self._spec_streak = 0
        self._loop_streak = 0
        self._last_action = RecoveryAction.NONE
        self._last_decision = None

    def _infer_arbiter(
        self,
        frame: np.ndarray,
        snapshot: StreamHealthSnapshot,
    ) -> tuple[ArbiterOutputs, bool, str | None]:
        if self._client is None:
            return _cpu_heuristic_arbiter(snapshot), True, "hailo-hub client unavailable"
        try:
            raw, infer_us = self._client.hub_infer(
                self.config.slot,
                frame,
                timeout_ms=self.config.timeout_ms,
            )
            return parse_arbiter_outputs(raw, infer_us=infer_us, from_npu=True), False, None
        except Exception as exc:  # fail-open on any hub transport, timeout, or format fault
            return _cpu_heuristic_arbiter(snapshot), True, str(exc)

    def observe(self, snapshot: StreamHealthSnapshot) -> RecoveryDecision:
        """Evaluate one causal decode step and return the bounded RecoveryDecision."""
        if self._last_step is not None and (
            snapshot.request_id != self._active_request_id or snapshot.step <= self._last_step
        ):
            self.reset(snapshot.request_id)
        self._active_request_id = snapshot.request_id
        self._last_step = snapshot.step

        frame = self._tracker.push(snapshot)
        arbiter, fallback_used, fallback_error = self._infer_arbiter(frame, snapshot)
        spec_hazard, loop_hazard, acute_spiral, hazard_score = _assess_hazards(snapshot, arbiter, self.config)

        self._spec_streak = self._spec_streak + 1 if spec_hazard else 0
        self._loop_streak = self._loop_streak + 1 if loop_hazard else 0
        self._hazard_streak = self._hazard_streak + 1 if (spec_hazard or loop_hazard) else 0

        action, greedy_clamped, rep_delta, freq_delta, reason = _select_recovery_action(
            snapshot=snapshot,
            cfg=self.config,
            spec_streak=self._spec_streak,
            loop_streak=self._loop_streak,
            hazard_streak=self._hazard_streak,
            acute_spiral=acute_spiral,
            fallback_used=fallback_used,
        )

        prev_action = self._last_action
        self._last_action = action
        decision = RecoveryDecision(
            step=snapshot.step,
            action=action,
            hazard_score=hazard_score,
            streak=self._hazard_streak,
            spec_streak=self._spec_streak,
            loop_streak=self._loop_streak,
            reason=reason,
            greedy=bool(snapshot.greedy),
            greedy_clamped=greedy_clamped,
            repeat_penalty_delta=rep_delta,
            frequency_penalty_delta=freq_delta,
            arbiter=arbiter,
            fallback_used=fallback_used,
            fallback_error=fallback_error,
            request_id=snapshot.request_id,
            advisory_ttl_steps=self.config.advisory_ttl_steps,
        )
        self._last_decision = decision

        if action != RecoveryAction.NONE or action != prev_action or fallback_used:
            self._events.append(
                RecoveryEvent(
                    timestamp_ns=time.monotonic_ns(),
                    request_id=snapshot.request_id,
                    step=snapshot.step,
                    action=action,
                    previous_action=prev_action,
                    streak=self._hazard_streak,
                    hazard_score=hazard_score,
                    reason=reason,
                    greedy=bool(snapshot.greedy),
                    greedy_clamped=greedy_clamped,
                    fallback_used=fallback_used,
                    infer_us=arbiter.infer_us,
                )
            )
        return decision

    def observe_trajectory(
        self,
        trace: Any,
        *,
        temperature: float = 0.0,
        greedy: bool | None = None,
        request_id: str | None = None,
    ) -> list[RecoveryDecision]:
        """Replay a recorded Trajectory strictly causally, isolating request state."""
        req = request_id if request_id is not None else getattr(trace, "name", None)
        self.reset(req)
        return [
            self.observe(
                StreamHealthSnapshot.from_trajectory(
                    trace,
                    t,
                    temperature=temperature,
                    greedy=greedy,
                    request_id=req,
                )
            )
            for t in range(len(trace.features))
        ]

    def to_advisory_flags(self) -> dict[str, Any]:
        """Return SHM advisory flags for the most recent step (or safe NONE defaults)."""
        if self._last_decision is not None:
            return self._last_decision.to_advisory_flags()
        return {
            "issued_step": 0,
            "valid_until_step": self.config.advisory_ttl_steps,
            "ane_exec_us": 0.0,
            "proactive_spiral_prob": 0.0,
            "spiral_prob_h8": 0.0,
            "spiral_prob_h16": 0.0,
            "preemptive_action": int(TIER2_ACTION_NONE),
            "recommended_phase_route": int(TIER2_ROUTE_KEEP_CURRENT),
            "route_confidence": 0.0,
            "backend_kind": int(TIER2_BACKEND_CPU_REF if self._client is None else TIER2_BACKEND_HAILO_10H_USB),
            "action": RecoveryAction.NONE.name,
            "disable_spec": False,
            "nudge_penalty": False,
            "staircut_early_exit": False,
            "failover_flagship": False,
            "repeat_penalty_delta": 0.0,
            "frequency_penalty_delta": 0.0,
            "recommended_drafter": ARBITER_DRAFTERS[0],
            "recommended_width": 0,
            "recommended_kv_mode": ARBITER_KV_MODES[0],
            "greedy": True,
            "greedy_clamped": False,
            "fallback_used": self._client is None,
        }


__all__ = [
    "ARBITER_DRAFTERS",
    "ARBITER_FEAT_DIM",
    "ARBITER_FRAMES",
    "ARBITER_INPUT_BYTES",
    "ARBITER_KV_MODES",
    "ARBITER_OUTPUT_BYTES",
    "ARBITER_OUT_DIM",
    "ARBITER_SLOT",
    "ARBITER_WIDTHS",
    "ArbiterOutputs",
    "CausalWindowTracker",
    "NpuDegenerationWatchdog",
    "RecoveryAction",
    "RecoveryDecision",
    "RecoveryEvent",
    "StreamHealthSnapshot",
    "WatchdogConfig",
    "parse_arbiter_outputs",
]
