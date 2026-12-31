"""Unit tests for Invention #5: Mid-Stream Degeneration Auto-Recovery Watchdog."""

from __future__ import annotations

import socket
import struct
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
LAYER_SPLICE_ROOT = REPO_ROOT / "layer-splice"
TIER2_DIR = LAYER_SPLICE_ROOT / "tier2-ane"
COMPOSER_SRC = REPO_ROOT / "composer" / "src"
RECEIPTS_DIR = LAYER_SPLICE_ROOT / "receipts"

for _p in (TIER2_DIR, COMPOSER_SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import hailo_policy  # noqa: E402
from hccomposer.reward_swap import Measurement, select  # noqa: E402
from hccomposer.staircut import StairTable, best_cut  # noqa: E402
from tier2_ane.hailo import HailoHubClient, HailoUnavailable  # noqa: E402
from tier2_ane.shm_bridge import (  # noqa: E402
    TIER2_ACTION_ADJUST_SAMPLING,
    TIER2_ACTION_ANCHOR_CHECKPOINT,
    TIER2_ACTION_DISABLE_SPEC,
    TIER2_ACTION_ESCALATE_PRECISION,
    TIER2_ACTION_NONE,
    TIER2_BACKEND_CPU_REF,
    TIER2_BACKEND_HAILO_10H_USB,
    TIER2_ROUTE_FALLBACK_MONOLITH,
    TIER2_ROUTE_KEEP_CURRENT,
    Tier2ShmClient,
)
from tier2_ane.trajectories import (  # noqa: E402
    Trajectory,
    load_real_trace_trajectories,
    simulate_trajectory,
)
from tier2_ane.watchdog_recovery import (  # noqa: E402
    ARBITER_FEAT_DIM,
    ARBITER_FRAMES,
    ARBITER_OUT_DIM,
    ARBITER_SLOT,
    CausalWindowTracker,
    NpuDegenerationWatchdog,
    RecoveryAction,
    StreamHealthSnapshot,
    WatchdogConfig,
)


class _StubHubClient:
    """In-memory stub speaking HailoHubClient.hub_infer."""

    def __init__(self, fn) -> None:
        self._fn = fn
        self.calls: list[tuple[str, bytes]] = []

    def hub_infer(self, slot: str, payload: bytes | np.ndarray, *, timeout_ms: int | None = None) -> tuple[bytes, int]:
        raw = (
            np.ascontiguousarray(payload, dtype="<f4").tobytes()
            if isinstance(payload, np.ndarray)
            else bytes(payload)
        )
        self.calls.append((slot, raw))
        return self._fn(slot, raw, timeout_ms)


def _pack_logits(
    *,
    h8: float = -1.5,
    h16: float = -1.5,
    hloop: float = -0.5,
    hveto: float = -0.5,
    draft: tuple[float, float, float] = (1.0, 0.2, -0.3),
    width: tuple[float, float, float, float, float] = (-0.5, 0.1, 0.2, 1.0, 0.4),
    kv: tuple[float, float, float, float] = (1.0, -0.2, -0.4, -0.5),
) -> bytes:
    arr = np.array([*draft, *width, h8, h16, hloop, hveto, *kv], dtype="<f4")
    assert arr.shape == (ARBITER_OUT_DIM,)
    return arr.tobytes()


def _make_snapshot(
    step: int,
    *,
    draft_k: int = 4,
    accept_ema: float = 0.7,
    entropy: float = 1.2,
    misses: int = 0,
    recurrence: int = 0,
    temperature: float = 0.7,
    greedy: bool | None = None,
    request_id: str | None = "req-1",
    prev_step_lost: bool = False,
) -> StreamHealthSnapshot:
    feats = (0.05 + step * 0.001, float(draft_k), accept_ema, 1.2, entropy, 0.2, 1.0, 0.02)
    return StreamHealthSnapshot(
        step=step,
        features=feats,
        recent_tokens=(101, 102, 103, 104, 105, 106, 107, 108 + step),
        misses=misses,
        recurrence=recurrence,
        kv_occupancy=feats[0],
        prev_step_lost=prev_step_lost,
        draft_k=draft_k,
        temperature=temperature,
        greedy=greedy,
        request_id=request_id,
    )


def _fp32(*values: float) -> bytes:
    return struct.pack(f">{len(values)}f", *values)


# ---------------------------------------------------------------------------
# 1. Strictly causal [1, 1, 8, 64] NHWC frame construction
# ---------------------------------------------------------------------------


def test_causal_window_matches_hailo_policy_and_has_zero_future_leakage() -> None:
    _, held_out = load_real_trace_trajectories(RECEIPTS_DIR)
    trace = next(tr for tr in held_out if tr.name == "real:counterpoint")
    expected_frames, _ = hailo_policy._featurize_arbiter_frames(trace)

    tracker = CausalWindowTracker()
    built = []
    for t in range(len(trace.features)):
        snap = StreamHealthSnapshot.from_trajectory(trace, t)
        frame = tracker.push(snap)
        assert frame.shape == (1, 1, ARBITER_FRAMES, ARBITER_FEAT_DIM)
        assert frame.dtype == np.float32
        assert frame.flags.c_contiguous
        built.append(frame[0])
    built_arr = np.stack(built)
    np.testing.assert_allclose(built_arr, expected_frames, atol=1e-5, rtol=1e-5)

    # Perturb every future field after pivot step and verify bit-exact invariance up to pivot.
    pivot = 20
    mut_feats = trace.features.copy()
    mut_feats[pivot + 1 :] = 99.0
    mut_tokens = trace.tokens.copy()
    mut_tokens[trace.offsets[pivot] :] = 99999
    mut_kv = trace.kv_occupancy.copy()
    mut_kv[pivot + 1 :] = 0.99
    mut_prefix = list(trace.prefix)
    for k in range(pivot + 1, len(mut_prefix)):
        mut_prefix[k] = (8, 8)
    mut_loses = (
        trace.step_loses.copy()
        if trace.step_loses is not None
        else np.zeros(len(trace.features), dtype=np.float32)
    )
    mut_loses[pivot:] = 1.0 - mut_loses[pivot:]

    mutated = Trajectory(
        name=trace.name,
        regime=trace.regime,
        features=mut_feats,
        tokens=mut_tokens,
        reactive_step=trace.reactive_step,
        vram_pressure=trace.vram_pressure,
        kv_occupancy=mut_kv,
        prompt_tokens=trace.prompt_tokens,
        hardware_flags=trace.hardware_flags,
        moe_k_label=trace.moe_k_label,
        route_label=trace.route_label,
        prefix=mut_prefix,
        offsets=trace.offsets,
        reason=trace.reason,
        step_loses=mut_loses,
        offered_seq=trace.offered_seq,
        matched_seq=trace.matched_seq,
    )

    tracker_mut = CausalWindowTracker()
    for t in range(pivot + 1):
        f_orig = built[t]
        f_mut = tracker_mut.push(StreamHealthSnapshot.from_trajectory(mutated, t))[0]
        np.testing.assert_array_equal(f_mut, f_orig)


def test_snapshot_rejects_illegal_boundary_inputs() -> None:
    with pytest.raises(ValueError, match="greedy"):
        StreamHealthSnapshot(step=0, features=(0.0,) * 8, temperature=0.0, greedy=False)
    with pytest.raises(ValueError, match="8"):
        StreamHealthSnapshot(step=0, features=(0.0,) * 7, temperature=0.5)
    with pytest.raises(ValueError, match="finite"):
        StreamHealthSnapshot(step=0, features=(float("nan"),) + (0.0,) * 7, temperature=0.5)
    with pytest.raises(ValueError, match="temperature"):
        StreamHealthSnapshot(step=0, features=(0.0,) * 8, temperature=-0.1)


# ---------------------------------------------------------------------------
# 2. Hysteresis escalation & cross-request streak reset
# ---------------------------------------------------------------------------


def test_hysteresis_ignores_single_step_glitch_and_escalates_non_greedy() -> None:
    seq = iter([
        _pack_logits(h8=1.2),  # t=0: single hazard spike -> streak=1 -> NONE
        _pack_logits(h8=-1.5),  # t=1: healthy -> resets streak to 0 -> NONE
        _pack_logits(h8=1.2),  # t=2: streak=1 -> NONE
        _pack_logits(h8=1.2),  # t=3: streak=2 -> DISABLE_SPEC
        _pack_logits(h8=1.2),  # t=4: streak=3 -> NUDGE_PENALTY
        _pack_logits(h8=1.2),  # t=5: streak=4 -> NUDGE_PENALTY
        _pack_logits(h8=1.2),  # t=6: streak=5 -> STAIRCUT_EARLY_EXIT
        _pack_logits(h8=1.2),  # t=7: streak=6 -> STAIRCUT_EARLY_EXIT
        _pack_logits(h8=1.2),  # t=8: streak=7 -> FAILOVER_FLAGSHIP
    ])
    client = _StubHubClient(lambda slot, raw, tms: (next(seq), 1350))
    wd = NpuDegenerationWatchdog(
        client,
        config=WatchdogConfig(min_streak=2, nudge_streak=3, early_exit_streak=5, failover_streak=7),
    )

    decisions = [wd.observe(_make_snapshot(t, draft_k=4, temperature=0.7)) for t in range(9)]
    assert [d.action for d in decisions] == [
        RecoveryAction.NONE,
        RecoveryAction.NONE,
        RecoveryAction.NONE,
        RecoveryAction.DISABLE_SPEC,
        RecoveryAction.NUDGE_PENALTY,
        RecoveryAction.NUDGE_PENALTY,
        RecoveryAction.STAIRCUT_EARLY_EXIT,
        RecoveryAction.STAIRCUT_EARLY_EXIT,
        RecoveryAction.FAILOVER_FLAGSHIP,
    ]
    assert decisions[4].repeat_penalty_delta > 0.0
    assert decisions[4].frequency_penalty_delta > 0.0
    assert decisions[3].repeat_penalty_delta == 0.0
    assert all(slot == ARBITER_SLOT and len(raw) == 2048 for slot, raw in client.calls)
    assert len(wd.events) >= 4


def test_request_boundary_resets_streaks_without_cross_request_bleed() -> None:
    client = _StubHubClient(lambda slot, raw, tms: (_pack_logits(h8=1.4), 1200))
    wd = NpuDegenerationWatchdog(client, config=WatchdogConfig(min_streak=2))

    # Request A hits streak=1 at step 0, then request B arrives -> must NOT fire at step 0!
    d_a0 = wd.observe(_make_snapshot(0, temperature=0.7, request_id="req-A"))
    assert d_a0.action == RecoveryAction.NONE
    assert d_a0.streak == 1

    d_b0 = wd.observe(_make_snapshot(0, temperature=0.7, request_id="req-B"))
    assert d_b0.action == RecoveryAction.NONE
    assert d_b0.streak == 1

    # Also test implicit reset when step returns to 0 with same request_id=None
    d_b1 = wd.observe(_make_snapshot(1, temperature=0.7, request_id="req-B"))
    assert d_b1.action == RecoveryAction.DISABLE_SPEC
    assert d_b1.streak == 2

    d_new0 = wd.observe(_make_snapshot(0, temperature=0.7, request_id="req-B"))
    assert d_new0.action == RecoveryAction.NONE
    assert d_new0.streak == 1


# ---------------------------------------------------------------------------
# 3. 0-ULP Greedy Safety Guard (CRITICAL)
# ---------------------------------------------------------------------------


def test_greedy_safety_guard_never_mutates_sampling_or_aborts_unless_armed() -> None:
    client = _StubHubClient(lambda slot, raw, tms: (_pack_logits(h8=2.5, hloop=1.8), 1100))

    # Default allow_greedy_abort=False with draft_k=4: ONLY parity-preserving DISABLE_SPEC
    wd_spec = NpuDegenerationWatchdog(client, config=WatchdogConfig(min_streak=2, allow_greedy_abort=False))
    for t in range(10):
        d = wd_spec.observe(_make_snapshot(t, draft_k=4, temperature=0.0, greedy=True))
        assert d.greedy is True
        assert d.action != RecoveryAction.NUDGE_PENALTY
        assert d.action not in (RecoveryAction.STAIRCUT_EARLY_EXIT, RecoveryAction.FAILOVER_FLAGSHIP)
        assert d.repeat_penalty_delta == 0.0
        assert d.frequency_penalty_delta == 0.0
        if t >= 1:
            assert d.action == RecoveryAction.DISABLE_SPEC
            assert d.greedy_clamped is True

    # Default allow_greedy_abort=False with draft_k=0 (already monolith): MUST stay NONE
    wd_mono = NpuDegenerationWatchdog(client, config=WatchdogConfig(min_streak=2, allow_greedy_abort=False))
    for t in range(10):
        d = wd_mono.observe(_make_snapshot(t, draft_k=0, temperature=0.0))
        assert d.action == RecoveryAction.NONE
        assert d.repeat_penalty_delta == 0.0
        if t >= 1:
            assert d.greedy_clamped is True

    # Armed allow_greedy_abort=True: NEVER NUDGE_PENALTY, but allows STAIRCUT_EARLY_EXIT / FAILOVER_FLAGSHIP
    wd_armed = NpuDegenerationWatchdog(
        client,
        config=WatchdogConfig(
            min_streak=2,
            nudge_streak=3,
            early_exit_streak=4,
            failover_streak=6,
            allow_greedy_abort=True,
            acute_h8_logit=9.0,
        ),
    )
    actions = []
    for t in range(8):
        d = wd_armed.observe(_make_snapshot(t, draft_k=4, temperature=0.0))
        assert d.action != RecoveryAction.NUDGE_PENALTY
        assert d.repeat_penalty_delta == 0.0
        assert d.frequency_penalty_delta == 0.0
        actions.append(d.action)
    assert actions[1] == RecoveryAction.DISABLE_SPEC
    assert actions[2] == RecoveryAction.DISABLE_SPEC  # NUDGE_PENALTY clamped to DISABLE_SPEC!
    assert RecoveryAction.STAIRCUT_EARLY_EXIT in actions
    assert RecoveryAction.FAILOVER_FLAGSHIP in actions


# ---------------------------------------------------------------------------
# 4. Fail-open on hub error / timeout / non-finite + real Unix socket protocol
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_fn",
    [
        lambda s, r, t: (_ for _ in ()).throw(HailoUnavailable("socket down")),
        lambda s, r, t: (_ for _ in ()).throw(TimeoutError("hub timeout")),
        lambda s, r, t: (_ for _ in ()).throw(OSError("EPIPE")),
        lambda s, r, t: (b"\x00" * 12, 100),  # truncated bytes
        lambda s, r, t: (np.full(ARBITER_OUT_DIM, np.nan, dtype="<f4").tobytes(), 100),
        lambda s, r, t: (np.full(ARBITER_OUT_DIM, np.inf, dtype="<f4").tobytes(), 100),
    ],
)
def test_fail_open_cpu_fallback_on_hub_faults(bad_fn) -> None:
    wd = NpuDegenerationWatchdog(_StubHubClient(bad_fn), config=WatchdogConfig(min_streak=2))
    d0 = wd.observe(_make_snapshot(0, draft_k=4, misses=6, accept_ema=0.10, temperature=0.0))
    d1 = wd.observe(_make_snapshot(1, draft_k=4, misses=7, accept_ema=0.08, temperature=0.0))
    assert d0.fallback_used is True and d0.fallback_error
    assert d1.fallback_used is True and d1.arbiter.from_npu is False
    assert d0.action == RecoveryAction.NONE
    assert d1.action == RecoveryAction.DISABLE_SPEC
    assert d1.repeat_penalty_delta == 0.0


def test_live_unix_socket_hailo_hub_client_roundtrip(tmp_path: Path) -> None:
    sock_path = tmp_path / "hailo-hub.sock"
    ready = threading.Event()
    stop = threading.Event()
    seen_slots: list[str] = []

    def serve() -> None:
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(sock_path))
        srv.listen(4)
        srv.settimeout(0.2)
        ready.set()
        try:
            while not stop.is_set():
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                with conn:
                    hdr = conn.recv(7)
                    cmd, slot_len, payload_len = struct.unpack("<BHI", hdr)
                    slot = conn.recv(slot_len).decode("utf-8")
                    body = b""
                    while len(body) < payload_len:
                        body += conn.recv(payload_len - len(body))
                    assert cmd == 1 and len(body) == 2048
                    seen_slots.append(slot)
                    out = _pack_logits(h8=1.3, h16=1.1, hloop=0.9, hveto=0.8)
                    conn.sendall(struct.pack("<BII", 0, len(out), 1400) + out)
        finally:
            srv.close()

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    assert ready.wait(timeout=2.0)
    try:
        wd = NpuDegenerationWatchdog(HailoHubClient(sock_path, timeout_ms=500), config=WatchdogConfig(min_streak=2))
        d0 = wd.observe(_make_snapshot(0, draft_k=4, temperature=0.8))
        d1 = wd.observe(_make_snapshot(1, draft_k=4, temperature=0.8))
        assert d0.fallback_used is False and d1.fallback_used is False
        assert d1.arbiter.from_npu is True and d1.arbiter.infer_us == 1400
        assert d1.action == RecoveryAction.DISABLE_SPEC
        assert seen_slots == [ARBITER_SLOT, ARBITER_SLOT]
    finally:
        stop.set()
        t.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 5. SHM seqlock advisory mapping & Tier2ShmClient integration
# ---------------------------------------------------------------------------


def test_advisory_flags_and_shm_seqlock_roundtrip(tmp_path: Path) -> None:
    logits = iter([
        _pack_logits(h8=-1.5),
        _pack_logits(h8=1.2),
        _pack_logits(h8=1.2),
        _pack_logits(h8=1.2),
        _pack_logits(h8=1.2),
        _pack_logits(h8=1.2),
        _pack_logits(h8=2.4),
    ])
    wd = NpuDegenerationWatchdog(
        _StubHubClient(lambda s, r, t: (next(logits), 1390)),
        config=WatchdogConfig(min_streak=2, nudge_streak=3, early_exit_streak=4, failover_streak=6),
    )
    decisions = [wd.observe(_make_snapshot(t, draft_k=4, temperature=0.7)) for t in range(7)]

    expected_shm_actions = [
        TIER2_ACTION_NONE,
        TIER2_ACTION_NONE,
        TIER2_ACTION_DISABLE_SPEC,
        TIER2_ACTION_ADJUST_SAMPLING,
        TIER2_ACTION_ANCHOR_CHECKPOINT,
        TIER2_ACTION_ANCHOR_CHECKPOINT,
        TIER2_ACTION_ESCALATE_PRECISION,
    ]
    for d, exp_act in zip(decisions, expected_shm_actions, strict=True):
        flags = d.to_advisory_flags()
        assert flags["preemptive_action"] == exp_act
        assert flags["backend_kind"] == TIER2_BACKEND_HAILO_10H_USB
    assert decisions[-1].to_advisory_flags()["recommended_phase_route"] == TIER2_ROUTE_FALLBACK_MONOLITH
    assert decisions[2].to_advisory_flags()["recommended_phase_route"] == TIER2_ROUTE_KEEP_CURRENT
    assert wd.to_advisory_flags()["failover_flagship"] is True

    shm_path = tmp_path / "tier2.shm"
    with Tier2ShmClient.create(shm_path) as shm:
        adv = decisions[-1].to_tier2_advisory(worker_alive_epoch=7)
        shm.publish_advisory(adv, increment_ane_jobs=1)
        polled = shm.poll_advisory(current_step=6)
        assert polled is not None
        assert polled.preemptive_action == TIER2_ACTION_ESCALATE_PRECISION
        assert polled.recommended_phase_route == TIER2_ROUTE_FALLBACK_MONOLITH
        assert polled.backend_kind == TIER2_BACKEND_HAILO_10H_USB
        assert polled.ane_exec_us == pytest.approx(1390.0)


# ---------------------------------------------------------------------------
# 6. Real spiral trajectories from layer-splice/receipts/*.jsonl
# ---------------------------------------------------------------------------


def test_real_receipt_trajectories_detect_degeneration_before_reactive_capture() -> None:
    cal_traces, eval_traces = load_real_trace_trajectories(RECEIPTS_DIR)
    params, _ = hailo_policy._build_temporal_arbiter_weights_and_calib(cal_traces)

    def fp32_ref_hub(_slot: str, raw: bytes, _tms: int | None) -> tuple[bytes, int]:
        frame_nhwc = np.frombuffer(raw, dtype="<f4").reshape(1, 1, ARBITER_FRAMES, ARBITER_FEAT_DIM)
        frame_nchw = np.transpose(frame_nhwc, (0, 3, 1, 2))
        y = hailo_policy.temporal_arbiter_reference(frame_nchw, params).reshape(ARBITER_OUT_DIM)
        return np.ascontiguousarray(y, dtype="<f4").tobytes(), 1380

    wd = NpuDegenerationWatchdog(_StubHubClient(fp32_ref_hub))

    early_leads: dict[str, int] = {}
    healthy_loop_fps = 0
    healthy_total = 0

    for tr in eval_traces:
        decisions = wd.observe_trajectory(tr, temperature=0.7)
        if tr.reactive_step is not None:
            fired = [d.step for d in decisions if d.step < tr.reactive_step and d.action != RecoveryAction.NONE]
            if fired:
                early_leads[tr.name] = tr.reactive_step - fired[0]
        else:
            healthy_total += 1
            aggressive = (
                RecoveryAction.NUDGE_PENALTY,
                RecoveryAction.STAIRCUT_EARLY_EXIT,
                RecoveryAction.FAILOVER_FLAGSHIP,
            )
            if any(d.action in aggressive for d in decisions):
                healthy_loop_fps += 1

    # Must catch multiple real degenerate trajectories strictly BEFORE reactive Watchdog fires
    assert len(early_leads) >= 4, f"expected early lead on >=4 real degenerate traces, got {early_leads}"
    assert all(lead > 0 for lead in early_leads.values())
    # Must maintain zero false-positive aggressive interventions on healthy real trajectories
    assert healthy_total == 27
    assert healthy_loop_fps == 0

    # Also verify early detection on simulated CoT spiral trajectory
    spiral = simulate_trajectory(42, "cot_spiral", 0)
    assert spiral.reactive_step is not None
    spiral_decisions = wd.observe_trajectory(spiral, temperature=0.7)
    early_spiral = [
        d.step for d in spiral_decisions if d.step < spiral.reactive_step and d.action != RecoveryAction.NONE
    ]
    assert early_spiral and (spiral.reactive_step - early_spiral[0]) > 0


# ---------------------------------------------------------------------------
# 7. Minimal optional hooks in reward_swap.py and staircut.py
# ---------------------------------------------------------------------------


def test_reward_swap_optional_recovery_hook_preserves_zero_ulp_gate() -> None:
    ref = _fp32(1.0, -0.0, 4.0)
    lossy = _fp32(1.0000001192092896, -0.0, 4.0)
    engines = [
        Measurement("draft-fast", latency_s=1.0, vram_bytes=4, output=ref),
        Measurement("flagship", latency_s=2.0, vram_bytes=12, output=ref),
        Measurement("lossy-flagship", latency_s=0.5, vram_bytes=2, output=lossy),
    ]

    # Without recovery, draft-fast dominates flagship on both latency and VRAM.
    base = select(engines, reference_output=ref, reward="latency")
    assert base.chosen == "draft-fast"
    assert base.rejected["flagship"] == "dominated"

    # Build a real FAILOVER_FLAGSHIP decision from NpuDegenerationWatchdog (acute h8=2.5).
    wd = NpuDegenerationWatchdog(
        _StubHubClient(lambda s, r, t: (_pack_logits(h8=2.5), 1200)),
        config=WatchdogConfig(min_streak=2),
    )
    wd.observe(_make_snapshot(0, temperature=0.7))
    failover = wd.observe(_make_snapshot(1, temperature=0.7))
    assert failover.action == RecoveryAction.FAILOVER_FLAGSHIP

    # With FAILOVER_FLAGSHIP, swaps to 0-ULP verified flagship even though draft-fast was faster,
    # while keeping Verdict.frontier as the true non-dominated Pareto frontier.
    swapped = select(engines, reference_output=ref, reward="latency", recovery=failover, flagship_name="flagship")
    assert swapped.chosen == "flagship"
    assert swapped.frontier == ("draft-fast",)
    assert "flagship" not in swapped.rejected
    assert swapped.rejected["lossy-flagship"] == "0-ULP parity"

    # Hard VRAM/latency limits STILL reject flagship even under FAILOVER_FLAGSHIP.
    vram_gated = select(
        engines, reference_output=ref, reward="latency",
        vram_limit_bytes=8, recovery=failover, flagship_name="flagship",
    )
    assert vram_gated.chosen == "draft-fast"
    assert vram_gated.rejected["flagship"] == "VRAM limit"

    # NEVER bypasses 0-ULP parity if requested flagship failed parity!
    blocked = select(engines, reference_output=ref, reward="latency", recovery=failover, flagship_name="lossy-flagship")
    assert blocked.chosen == "draft-fast"
    assert blocked.rejected["lossy-flagship"] == "0-ULP parity"

    # Non-failover decision leaves normal Pareto selection untouched.
    wd_ok = NpuDegenerationWatchdog(_StubHubClient(lambda s, r, t: (_pack_logits(), 1200)))
    ok_dec = wd_ok.observe(_make_snapshot(0, temperature=0.7))
    unchanged = select(engines, reference_output=ref, reward="latency", recovery=ok_dec, flagship_name="flagship")
    assert unchanged == base


def test_watchdog_config_and_default_advisory_flags() -> None:
    with pytest.raises(ValueError, match="streak"):
        WatchdogConfig(min_streak=4, nudge_streak=2)
    with pytest.raises(ValueError, match="timeout_ms"):
        WatchdogConfig(timeout_ms=0)

    wd = NpuDegenerationWatchdog(client=None, hub_sock=Path("/nonexistent/hailo-hub.sock"))
    initial = wd.to_advisory_flags()
    assert initial["action"] == "NONE"
    assert initial["preemptive_action"] == TIER2_ACTION_NONE
    assert initial["repeat_penalty_delta"] == 0.0

    # Fail-open over missing socket returns CPU fallback cleanly without raising.
    dec = wd.observe(_make_snapshot(0, temperature=0.0))
    assert dec.fallback_used is True
    assert dec.to_advisory_flags()["backend_kind"] == TIER2_BACKEND_CPU_REF
    wd.clear_events()
    assert wd.events == ()


def test_staircut_optional_recovery_hook_cuts_on_veto_and_early_exit() -> None:
    table = StairTable(((8, 75.5), (16, 74.4), (24, 83.1), (32, 87.8)))
    q = tuple([0.9] * 15 + [0.05] * 5)

    normal = best_cut(q, table, 5.0, 3.0)
    assert normal.kept == 15 and normal.rows == 16

    wd = NpuDegenerationWatchdog(
        _StubHubClient(lambda s, r, t: (_pack_logits(h8=1.2), 1200)),
        config=WatchdogConfig(min_streak=2, nudge_streak=3, early_exit_streak=4, failover_streak=5),
    )
    d0 = wd.observe(_make_snapshot(0, draft_k=4, temperature=0.7))  # NONE
    d1 = wd.observe(_make_snapshot(1, draft_k=4, temperature=0.7))  # DISABLE_SPEC
    d2 = wd.observe(_make_snapshot(2, draft_k=4, temperature=0.7))  # NUDGE_PENALTY
    d3 = wd.observe(_make_snapshot(3, draft_k=4, temperature=0.7))  # STAIRCUT_EARLY_EXIT
    d4 = wd.observe(_make_snapshot(4, draft_k=4, temperature=0.7))  # FAILOVER_FLAGSHIP

    assert best_cut(q, table, 5.0, 3.0, recovery=d0) == normal
    assert best_cut(q, table, 5.0, 3.0, recovery=d2) == normal

    for stop_dec in (d1, d3, d4):
        cut = best_cut(q, table, 5.0, 3.0, recovery=stop_dec)
        assert cut.kept == 0
        assert cut.rows == 1
        assert cut.sum_q == 0.0
        assert cut.tokens_per_ms > 0.0

    # Validation still rejects bad q even when recovery triggers early exit.
    with pytest.raises(ValueError, match="node q"):
        best_cut((0.5, float("nan")), table, 5.0, 3.0, recovery=d3)


# ---------------------------------------------------------------------------
# 8. Regression tests for cross-model review findings
# ---------------------------------------------------------------------------


def test_reset_clears_stale_decision_for_advisory_reward_swap_and_staircut() -> None:
    ref = _fp32(1.0, -0.0, 4.0)
    engines = [
        Measurement("draft-fast", latency_s=1.0, vram_bytes=4, output=ref),
        Measurement("flagship", latency_s=2.0, vram_bytes=12, output=ref),
    ]
    table = StairTable(((8, 75.5), (16, 74.4), (24, 83.1), (32, 87.8)))
    q = tuple([0.9] * 15 + [0.05] * 5)

    wd = NpuDegenerationWatchdog(
        _StubHubClient(lambda s, r, t: (_pack_logits(h8=2.5), 1200)),
        config=WatchdogConfig(min_streak=2),
    )
    wd.observe(_make_snapshot(0, temperature=0.7, request_id="req-old"))
    dec = wd.observe(_make_snapshot(1, temperature=0.7, request_id="req-old"))
    assert dec.action == RecoveryAction.FAILOVER_FLAGSHIP
    assert wd.to_advisory_flags()["failover_flagship"] is True
    assert select(
        engines, reference_output=ref, reward="latency", recovery=wd, flagship_name="flagship"
    ).chosen == "flagship"
    assert best_cut(q, table, 5.0, 3.0, recovery=wd).kept == 0

    # After reset(), no stale FAILOVER_FLAGSHIP or penalty deltas remain.
    wd.reset("req-new")
    flags = wd.to_advisory_flags()
    assert flags["action"] == "NONE"
    assert flags["failover_flagship"] is False
    assert flags["disable_spec"] is False
    assert flags["staircut_early_exit"] is False
    assert flags["repeat_penalty_delta"] == 0.0
    assert flags["frequency_penalty_delta"] == 0.0
    assert select(
        engines, reference_output=ref, reward="latency", recovery=wd, flagship_name="flagship"
    ).chosen == "draft-fast"
    assert best_cut(q, table, 5.0, 3.0, recovery=wd).kept == 15


def test_cross_request_streak_never_leaks_through_none_request_id() -> None:
    client = _StubHubClient(lambda s, r, t: (_pack_logits(h8=2.5), 1200))
    wd = NpuDegenerationWatchdog(client, config=WatchdogConfig(min_streak=2))

    # A (step=0) -> None (step=1) -> B (step=2) must reset on every identity change!
    d_a = wd.observe(_make_snapshot(0, temperature=0.7, request_id="req-A"))
    d_none = wd.observe(_make_snapshot(1, temperature=0.7, request_id=None))
    d_b = wd.observe(_make_snapshot(2, temperature=0.7, request_id="req-B"))

    assert d_a.streak == 1 and d_a.action == RecoveryAction.NONE
    assert d_none.streak == 1 and d_none.action == RecoveryAction.NONE
    assert d_b.streak == 1 and d_b.action == RecoveryAction.NONE

    # Consecutive steps within the same anonymous (None) stream still accumulate properly.
    wd.reset(None)
    d0 = wd.observe(_make_snapshot(0, temperature=0.7, request_id=None))
    d1 = wd.observe(_make_snapshot(1, temperature=0.7, request_id=None))
    assert d0.streak == 1 and d0.action == RecoveryAction.NONE
    assert d1.streak == 2 and d1.action == RecoveryAction.FAILOVER_FLAGSHIP


def test_simulated_trajectory_step0_is_strictly_causal_and_matches_hailo_policy() -> None:
    # simulate_trajectory uses offsets=[0, 1, 2, ...] where offsets[0] == 0 (zero tokens emitted yet).
    trace = simulate_trajectory(42, "cot_spiral", 0)
    assert trace.offsets[0] == 0
    expected_frames, _ = hailo_policy._featurize_arbiter_frames(trace)

    tracker = CausalWindowTracker()
    built = np.stack(
        [tracker.push(StreamHealthSnapshot.from_trajectory(trace, t))[0] for t in range(len(trace.features))]
    )
    np.testing.assert_array_equal(built[:, :, :, 32:], expected_frames[:, :, :, 32:])
    np.testing.assert_allclose(built, expected_frames, atol=1e-4, rtol=1e-4)
    # At step 0 with offset == 0, all 24 token-bucket channels must be zero (zero future leakage).
    assert np.all(built[0, 0, :, 32:56] == 0.0)
    assert np.all(expected_frames[0, 0, :, 32:56] == 0.0)

    # Mutating future tokens[0] must change ZERO values in either builder at step 0, and both stay bit-exact equal.
    mut_tokens = trace.tokens.copy()
    mut_tokens[0] = (int(mut_tokens[0]) + 7) % 50000
    mutated = Trajectory(
        name=trace.name,
        regime=trace.regime,
        features=trace.features.copy(),
        tokens=mut_tokens,
        reactive_step=trace.reactive_step,
        vram_pressure=trace.vram_pressure,
        kv_occupancy=trace.kv_occupancy.copy(),
        prompt_tokens=trace.prompt_tokens,
        hardware_flags=trace.hardware_flags,
        moe_k_label=trace.moe_k_label.copy(),
        route_label=trace.route_label.copy(),
        prefix=list(trace.prefix),
        offsets=list(trace.offsets),
        reason=trace.reason,
        step_loses=trace.step_loses.copy() if trace.step_loses is not None else None,
        offered_seq=trace.offered_seq.copy() if trace.offered_seq is not None else None,
        matched_seq=trace.matched_seq.copy() if trace.matched_seq is not None else None,
    )
    f_wd_orig = CausalWindowTracker().push(StreamHealthSnapshot.from_trajectory(trace, 0))
    f_wd_mut = CausalWindowTracker().push(StreamHealthSnapshot.from_trajectory(mutated, 0))
    f_hp_orig = hailo_policy._featurize_arbiter_frames(trace)[0][:1]
    f_hp_mut = hailo_policy._featurize_arbiter_frames(mutated)[0][:1]

    np.testing.assert_array_equal(f_wd_orig, f_wd_mut)
    np.testing.assert_array_equal(f_hp_orig, f_hp_mut)
    np.testing.assert_array_equal(f_wd_orig, f_hp_orig)

