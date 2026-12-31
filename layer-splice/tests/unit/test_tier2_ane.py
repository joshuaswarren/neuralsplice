"""Unit & integration tests for Tier-2 ANE Neural Metacontroller & SHM control plane."""

from __future__ import annotations

import json
import math
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

LAYER_SPLICE_ROOT = Path(__file__).resolve().parents[2]
TIER2_DIR = LAYER_SPLICE_ROOT / "tier2-ane"
SPLICE_CORE_DIR = LAYER_SPLICE_ROOT / "native" / "splice-core"
TIER2_SHM_TOOL = SPLICE_CORE_DIR / "zig-out" / "bin" / "tier2-shm-tool"
ARTIFACTS_H13 = TIER2_DIR / "artifacts" / "h13"
RECEIPTS_DIR = LAYER_SPLICE_ROOT / "receipts"

if str(TIER2_DIR) not in sys.path:
    sys.path.insert(0, str(TIER2_DIR))

from tier2_ane.ane_runtime import Tier2NeuralEngine, ane_device_available  # noqa: E402
from tier2_ane.model import TemporalNeuralController, train_controller  # noqa: E402
from tier2_ane.shm_bridge import (  # noqa: E402
    TIER2_ACTION_ADJUST_SAMPLING,
    TIER2_BACKEND_CPU_REF,
    TIER2_ROUTE_XKV_PREFILL_OFFLOAD,
    TIER2_SHM_BYTES,
    Tier2Advisory,
    Tier2ShmClient,
    compute_eq4_rescale,
)
from tier2_ane.trajectories import build_dataset, extract_windows, load_real_trace_trajectories  # noqa: E402
from tier2_ane.worker import Tier2Worker  # noqa: E402


def test_real_watchdog_replays_every_emitted_token_without_imputation(tmp_path: Path) -> None:
    source = RECEIPTS_DIR / "2026-12-13-conductor-captures.jsonl"
    rows = [json.loads(line) for path in sorted(RECEIPTS_DIR.glob("*-conductor-captures.jsonl"))
            for line in path.read_text().splitlines()]
    train, held_out = load_real_trace_trajectories(RECEIPTS_DIR)
    assert len(train) == 53 and len(held_out) == len(rows) == 34
    assert not {tr.name for tr in train}.intersection(tr.name for tr in held_out)
    for capture, trace in zip(rows, held_out, strict=True):
        np.testing.assert_array_equal(trace.tokens, capture["token_ids"])
        np.testing.assert_array_equal(trace.features, np.array([r["f"] for r in capture["rounds"]], dtype=np.float32))
    assert [(tr.name, tr.reactive_step, tr.reason) for tr in held_out if tr.reactive_step is not None] == [
        ("real:ledger", 11, "spec_acceptance_collapse"),
        ("real:concurrency", 36, "spec_acceptance_collapse"),
        ("real:drums", 16, "repetition_loop"),
        ("real:grid", 24, "spec_acceptance_collapse"),
        ("real:percussion", 64, "repetition_loop"),
        ("real:mandolin", 76, "repetition_loop"),
        ("real:counterpoint", 75, "repetition_loop"),
    ]
    _, _, _, _, moe, route, _ = extract_windows(train)
    assert np.all(moe == -1) and np.all(route == -1)
    first = held_out[0]
    windows = first.windows()
    assert not windows[0, :-1].any()
    np.testing.assert_array_equal(windows[:, -1], first.features)
    np.testing.assert_array_equal(windows[15], first.features[:16])

    # Changing this round's emitted IDs cannot change its decision inputs.
    changed = json.loads(json.dumps(rows[0]))
    changed["token_ids"][1:] = [changed["token_ids"][0]] * (len(first.tokens) - 1)
    (tmp_path / source.name).write_text(json.dumps(changed))
    other = load_real_trace_trajectories(tmp_path)[1][0]
    assert first.prefix[0] == other.prefix[0] == (0, 0)
    assert other.prefix[1][1] == min(8, changed["rounds"][0]["accepted"])
    assert other.prefix[-1][1] == 8

    capture = rows[0]
    path = tmp_path / source.name
    path.write_text((json.dumps(capture) + "\n") * 2)
    with pytest.raises(ValueError, match="duplicate prompt"):
        load_real_trace_trajectories(tmp_path)
    del capture["token_ids"][1:1 + capture["rounds"][0]["accepted"]]
    capture["rounds"][0].update(accepted=0, matched=0)
    path.write_text(json.dumps(capture))
    with pytest.raises(ValueError, match="invalid captured acceptance"):
        load_real_trace_trajectories(tmp_path)
    capture["token_ids"].pop()
    path.write_text(json.dumps(capture))
    with pytest.raises(ValueError, match="token count"):
        load_real_trace_trajectories(tmp_path)


def _find_zig() -> Path | None:
    for cand in (
        shutil.which("zig"),
        Path.home() / ".local" / "bin" / "zig",
        Path.home() / ".local" / "zig-0.17.1" / "zig",
    ):
        if cand is not None:
            p = Path(cand)
            if p.is_file() and os.access(p, os.X_OK):
                return p
    return None


def test_zig_path_precedes_local_install(monkeypatch, tmp_path):
    local = tmp_path / ".local/zig-0.17.1/zig"
    local.parent.mkdir(parents=True)
    local.symlink_to(sys.executable)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(shutil, "which", lambda _: sys.executable)
    assert _find_zig() == Path(sys.executable)


def _ensure_tier2_shm_tool() -> Path | None:
    if TIER2_SHM_TOOL.is_file():
        return TIER2_SHM_TOOL
    zig = _find_zig()
    if zig is None or not (SPLICE_CORE_DIR / "build.zig").is_file():
        return None
    res = subprocess.run(
        [str(zig), "build", "-Doptimize=ReleaseFast"],
        cwd=SPLICE_CORE_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    return TIER2_SHM_TOOL if res.returncode == 0 and TIER2_SHM_TOOL.is_file() else None


def _stress_publisher(path, start):
    with Tier2ShmClient.open(path) as page:
        start.set()
        for i in range(1, 10001):
            page.push_telemetry_window(np.full((16, 8), i, dtype=np.float32), i, prompt_tokens=i)
            page.publish_advisory(Tier2Advisory(
                issued_step=i, valid_until_step=i + 1, issued_timestamp_ns=i, ane_exec_us=float(i),
                proactive_spiral_prob=0, spiral_prob_h8=0, spiral_prob_h16=0, preemptive_action=0,
                recommended_moe_k=8, eq4_rescale_enabled=False, eq4_alpha_hint=1, moe_difficulty_score=0,
                recommended_phase_route=0, route_confidence=0, backend_kind=TIER2_BACKEND_CPU_REF,
                worker_alive_epoch=i,
            ))


def test_sequence_wrap_preserves_even_publication(tmp_path):
    with Tier2ShmClient.create(tmp_path / "wrap.shm") as page:
        # Zero is the unpublished sentinel, even after counter wrap.
        page._reg.telemetry.telem_seq = (1 << 64) - 2
        page.push_telemetry_window(np.ones((16, 8)), 7)
        assert page.read_telemetry_window().latest_step == 7


def test_multiprocess_seqlock_never_returns_mixed_generations(tmp_path):
    path = tmp_path / "stress.shm"
    ctx = multiprocessing.get_context("spawn")
    start = ctx.Event()
    with Tier2ShmClient.create(path) as reader:
        writer = ctx.Process(target=_stress_publisher, args=(path, start))
        writer.start()
        try:
            assert start.wait(60)  # a spawned interpreter starts slowly on a busy host
            seen, replies = set(), set()
            deadline = time.monotonic() + 15
            while 10000 not in seen or 10000 not in replies:
                assert time.monotonic() < deadline
                snap = reader.read_telemetry_window()
                if snap:
                    assert snap.latest_step == snap.prompt_tokens == snap.telem_seq // 2
                    assert np.all(snap.window_features == snap.latest_step)
                    seen.add(snap.latest_step)
                adv = reader.poll_advisory(0)
                if adv:
                    assert adv.issued_step == adv.worker_alive_epoch == adv.issued_timestamp_ns == adv.ane_exec_us
                    assert adv.valid_until_step == adv.issued_step + 1
                    replies.add(adv.issued_step)
            writer.join(5)
            assert writer.exitcode == 0 and min(len(seen), len(replies)) > 1
        finally:
            if writer.is_alive():
                writer.terminate()
                writer.join()


def test_shm_abi_layout_and_seqlock_roundtrip(tmp_path: Path) -> None:
    shm = tmp_path / "tier2.shm"
    with Tier2ShmClient.create(shm, default_ttl_steps=12) as prod:
        assert shm.stat().st_size == TIER2_SHM_BYTES
        assert prod.poll_advisory(1) is None

        win = np.arange(16 * 8, dtype=np.float32).reshape(16, 8) * 0.01
        prod.push_telemetry_window(win, latest_step=25, draft_k_cur=4, moe_k_train=8, misses=5,
                                   recurrence=3, cycle_progress=1.5)

        with Tier2ShmClient.open(shm) as worker:
            snap = worker.read_telemetry_window()
            assert snap is not None
            assert snap.latest_step == 25
            assert (snap.misses, snap.recurrence) == (5, 3)
            assert snap.cycle_progress == 1.5
            assert np.allclose(snap.window_features, win, atol=1e-6)

            worker.publish_advisory(
                Tier2Advisory(
                    issued_step=25,
                    valid_until_step=37,
                    issued_timestamp_ns=999,
                    ane_exec_us=92.5,
                    proactive_spiral_prob=0.84,
                    spiral_prob_h8=0.79,
                    spiral_prob_h16=0.84,
                    preemptive_action=TIER2_ACTION_ADJUST_SAMPLING,
                    recommended_moe_k=16,
                    eq4_rescale_enabled=True,
                    eq4_alpha_hint=1.05,
                    moe_difficulty_score=0.88,
                    recommended_phase_route=TIER2_ROUTE_XKV_PREFILL_OFFLOAD,
                    route_confidence=0.91,
                    backend_kind=TIER2_BACKEND_CPU_REF,
                    worker_alive_epoch=1,
                )
            )

        adv = prod.poll_advisory(30)
        assert adv is not None
        assert adv.recommended_moe_k == 16
        assert adv.eq4_rescale_enabled is True
        assert adv.recommended_phase_route == TIER2_ROUTE_XKV_PREFILL_OFFLOAD

        # Expired TTL fails open cleanly
        assert prod.poll_advisory(38) is None

        # Odd seqlock (simulated writer mid-write / crash) fails open without blocking
        prod._reg.advisory.advisory_seq = 5
        assert prod.poll_advisory(30) is None


def test_conductor_actions_keep_the_target_greedy():
    from tier2_ane.shm_bridge import (
        TIER2_ACTION_ANCHOR_CHECKPOINT, TIER2_ACTION_DISABLE_SPEC,
        TIER2_ACTION_ESCALATE_PRECISION,
    )
    from tier2_ane.trajectories import decide_preemptive_action

    assert decide_preemptive_action(.65, .75, 3) == TIER2_ACTION_ADJUST_SAMPLING
    assert decide_preemptive_action(.95, .75, 3) == TIER2_ACTION_DISABLE_SPEC
    assert decide_preemptive_action(.8, .75, 0) == TIER2_ACTION_ANCHOR_CHECKPOINT
    assert decide_preemptive_action(.95, .75, 0) == TIER2_ACTION_ESCALATE_PRECISION


def test_eq4_moe_expert_rescaling() -> None:
    probs = np.array(
        [0.30, 0.20, 0.15, 0.10, 0.08, 0.05, 0.04, 0.03, 0.02, 0.01, 0.01, 0.005, 0.002, 0.001, 0.001, 0.001],
        dtype=np.float32,
    )
    w8, a8 = compute_eq4_rescale(probs, r_active=8, k_train=8)
    assert np.isclose(a8, 1.0, atol=1e-5)
    assert np.isclose(np.sum(w8), 1.0, atol=1e-5)

    w4, a4 = compute_eq4_rescale(probs, r_active=4, k_train=8)
    assert np.count_nonzero(w4) == 4
    assert np.isclose(a4, 0.75 / 0.95, atol=1e-5)
    assert np.isclose(np.sum(w4), a4, atol=1e-5)

    w16, a16 = compute_eq4_rescale(probs, r_active=16, k_train=8)
    assert np.isclose(a16, 1.0 / 0.95, atol=1e-5)
    assert np.isclose(np.sum(w16), a16, atol=1e-5)


def test_cross_language_zig_python_shm_and_poll_latency(tmp_path: Path) -> None:
    tool = _ensure_tier2_shm_tool()
    if tool is None:
        pytest.skip("tier2-shm-tool binary and zig 0.17.1 unavailable on host")

    shm = tmp_path / "cross.shm"
    r1 = subprocess.run([str(tool), "create", str(shm)], capture_output=True, text=True, check=True)
    assert json.loads(r1.stdout)["ok"] is True

    pkg = ARTIFACTS_H13 if (ARTIFACTS_H13 / "weights.npz").is_file() else tmp_path / "pkg"
    if not (pkg / "weights.npz").is_file():
        tr, _ = build_dataset(RECEIPTS_DIR, n_per_regime_train=8, n_per_regime_val=4)
        Xt, mt, yh8, yh16, ymoe, yroute, wt = extract_windows(tr)
        model, _ = train_controller(Xt, mt, yh8, yh16, ymoe, yroute, wt, epochs=25)
        model.save(pkg / "weights.npz")

    w = Tier2Worker(shm, pkg, backend="cpu", ttl_steps=16)
    try:
        snap = w.shm.read_telemetry_window()
        assert (snap.misses, snap.recurrence) == (6, 2)
        assert snap.cycle_progress == 1.25
        assert w.step_once() is True
    finally:
        w.close()

    strict_bench = os.environ.get("SPLICE_STRICT_SHM_BENCH") == "1"

    # Zig reads Python-published advisory within TTL
    r2 = subprocess.run([str(tool), "push-and-poll", str(shm), "20"], capture_output=True, text=True, check=True)
    d2 = json.loads(r2.stdout)
    assert d2["ok"] is True
    assert d2["hit"] is True
    assert d2["issued_step"] == 16
    assert d2["valid_until_step"] == 32
    assert isinstance(d2["poll_ns"], int) and d2["poll_ns"] >= 0
    if strict_bench:
        assert d2["poll_ns"] < 50_000  # single syscall+clock wrapper overhead well under 50 us

    # Zig fails open on expired TTL (step 40 > valid_until_step 32)
    r3 = subprocess.run([str(tool), "push-and-poll", str(shm), "40"], capture_output=True, text=True, check=True)
    d3 = json.loads(r3.stdout)
    assert d3["ok"] is True
    assert d3["hit"] is False
    assert d3["stale"] == 1
    assert d3["torn"] == 0

    # Zig tight-loop poll microbenchmark (always reports positive finite ns_per_poll;
    # strict < 50.0 ns/poll wall-clock gate requires SPLICE_STRICT_SHM_BENCH=1).
    bench_shm = tmp_path / "bench.shm"
    r4 = subprocess.run([str(tool), "bench", str(bench_shm), "200000"], capture_output=True, text=True, check=True)
    d4 = json.loads(r4.stdout)
    assert d4["ok"] is True
    assert math.isfinite(d4["ns_per_poll"]) and d4["ns_per_poll"] > 0.0
    if strict_bench:
        assert d4["ns_per_poll"] < 50.0


def test_prefix_support_is_not_an_independent_alarm():
    from tier2_ane.trajectories import AlertHysteresis

    gate = AlertHysteresis()
    win = np.zeros((16, 8), dtype=np.float32)
    for _ in range(3):
        assert not gate.step(1., 1., 2, win, 16, 4, 2)
        assert not gate.step(0., 0., 2, win, 16, 8, 8)
    assert gate.step(1., 1., 2, win, 1, 5, 0)
    assert gate.step(1., 1., 2, win, 1, 0, 3)
    win[-1, 2:4] = [0.8, 1.]
    assert not gate.step(1., 1., 2, win, 15, 0, 0)
    assert gate.step(1., 1., 2, win, 16, 0, 0)


def test_temporal_context_uses_only_overlapping_frames():
    from tier2_ane.model import TemporalContext

    history = TemporalContext()
    rows = np.arange(80 * 8, dtype=np.float32).reshape(80, 8)
    for step in (*range(16, 80, 8), 79, 80):
        history.update(rows[step - 16:step], step, 16)
    np.testing.assert_array_equal(history.frames, rows[16:])
    history.update(rows[-16:], 80, 16)
    assert not history.frames[:-16].any()
    history.update(np.zeros((16, 8), dtype=np.float32), 81, 1)
    assert not history.frames.any()
    history.update(rows[-16:], 100, 16)
    assert not history.frames[:-16].any()


def test_worker_warns_before_a_captured_loop_via_shm(tmp_path: Path) -> None:
    _, captures = load_real_trace_trajectories(RECEIPTS_DIR)
    case = next(t for t in captures if t.name == "real:counterpoint")
    assert case.reason == "repetition_loop" and case.reactive_step > 64
    path = tmp_path / "replay.shm"
    with Tier2ShmClient.create(path) as page:
        worker = Tier2Worker(path, ARTIFACTS_H13, backend="cpu")
        try:
            for i, window in enumerate(case.windows()[:case.reactive_step]):
                page.push_telemetry_window(
                    window, latest_step=i + 1, valid_steps=min(i + 1, 16),
                    prompt_tokens=case.prompt_tokens, kv_occupancy=case.kv_occupancy[i],
                    draft_k_cur=int(case.features[i, 1]), misses=case.prefix[i][0],
                    recurrence=case.prefix[i][1], cycle_progress=case.cycle_progress(i),
                )
                assert worker.step_once()
                if page.poll_advisory(i + 1).preemptive_action:
                    assert case.offsets[i] < case.offsets[case.reactive_step]
                    break
            else:
                pytest.fail("no advisory before the reactive watchdog fired")
        finally:
            worker.close()


def test_worker_alert_streak_cannot_cross_requests(tmp_path: Path) -> None:
    train, _ = load_real_trace_trajectories(RECEIPTS_DIR)
    # This calibration window is between the two-hit and instant thresholds.
    window = next(t for t in train if t.name == "real:cal6").features[18:34]
    path = tmp_path / "worker.shm"
    with Tier2ShmClient.create(path) as page:
        worker = Tier2Worker(path, ARTIFACTS_H13, backend="cpu")
        try:
            for step, alert in [(16, False), (17, True), (33, False)]:
                page.push_telemetry_window(window, step, recurrence=3)
                assert worker.step_once()
                adv = page.poll_advisory(step)
                assert 0.78 <= adv.spiral_prob_h8 < 0.90
                assert bool(adv.preemptive_action) is alert
        finally:
            worker.close()


def test_proactive_spiral_lead_time_and_cpu_parity(tmp_path: Path) -> None:
    if (ARTIFACTS_H13 / "weights.npz").is_file():
        pkg = ARTIFACTS_H13
    else:
        pkg = tmp_path / "trained"
        tr, _ = build_dataset(RECEIPTS_DIR, n_per_regime_train=14, n_per_regime_val=8)
        Xt, mt, yh8, yh16, ymoe, yroute, wt = extract_windows(tr)
        model, _ = train_controller(Xt, mt, yh8, yh16, ymoe, yroute, wt, epochs=60)
        model.save(pkg / "weights.npz")

    sys.path.insert(0, str(TIER2_DIR))
    from live_ane_verify import verify_live_ane  # noqa: E402

    rep = verify_live_ane(pkg, receipts_dir=RECEIPTS_DIR, bench_iters=40, warmup=5, backend="cpu")
    lead = rep["proactive_spiral_lead_time"]
    assert lead["catch_rate"] >= 0.85
    assert lead["lead_tokens_p50"] >= 8.0
    assert lead["normal_false_alarms"] <= 3
    assert lead["real_trace_false_alarms"] == 0
    assert lead["simulated_reactive"] == 24
    assert lead["simulated_caught"] / 24 >= 0.85
    assert lead["real_trace_reactive"] == 7
    assert lead["real_trace_trajectories"] == 34
    assert lead["real_trace_short"] == 1
    assert lead["spiral_trajectories"] == 31
    assert lead["real_trace_scored_normal"] == 27
    # Score all cutoffs, not just a weak rejection threshold.
    controls = lead["period_or_misses"]
    assert controls["period_only"] == {"early": 2, "false_alarms": 0}
    assert controls["5"] == {"early": 5, "false_alarms": 5}
    assert lead["real_trace_caught"] > max(
        row["early"] for row in controls.values() if not row["false_alarms"])
    assert any(r["event"] == "repetition_loop" and r["reactive_step"] > 16
               and (r["lead_tokens"] or 0) > 0 for r in lead["real_results"])
    original = lead["real_results"][:16]
    assert sum(r["reactive_step"] is not None for r in original) == 5
    early = sum(r["first_alert"] is not None and r["first_alert"] < r["reactive_step"]
                for r in original if r["reactive_step"] is not None)
    assert (early + lead["simulated_caught"]) / 29 >= 0.85
    assert lead["real_trace_caught"] + lead["simulated_caught"] == lead["caught_before_reactive"]


@pytest.mark.skipif(
    not ane_device_available() or not (ARTIFACTS_H13 / "tier2_package.json").is_file(),
    reason="Requires live Apple Silicon ANE (/dev/accel/accel0 + libane_python.so + compiled ANEC package)",
)
def test_live_apple_ane_hardware_execution() -> None:
    sys.path.insert(0, str(TIER2_DIR))
    from live_ane_verify import verify_live_ane  # noqa: E402

    rep = verify_live_ane(ARTIFACTS_H13, receipts_dir=RECEIPTS_DIR, bench_iters=100, warmup=10, backend="ane")
    assert rep["ane_hardware_active"] is True
    assert rep["latency_us"]["ane_p50_us"] < 3000.0  # < 3 ms ANE cadence
    assert rep["numerical_parity"]["max_abs_logit_diff"] < 0.05
    assert rep["proactive_spiral_lead_time"]["catch_rate"] >= 0.85
    assert rep["proactive_spiral_lead_time"]["lead_tokens_p50"] >= 8.0
    if rep["ane_sysfs_delta"] is not None:
        assert rep["ane_sysfs_delta"]["jobs_delta"] > 0
    if rep["gpu_contention_check"] is not None:
        assert rep["gpu_contention_check"]["tier2_process_gpu_fds"] == 0


def test_advisory_file_is_owner_only_on_reuse(tmp_path):
    from tier2_ane.shm_bridge import Tier2ShmClient
    path = tmp_path / 'reuse.shm'
    path.touch()
    path.chmod(0o644)
    with Tier2ShmClient.create(path):
        assert path.stat().st_mode & 0o777 == 0o600


def test_worker_state_round_trips_across_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the advisory epoch crosses a restart: TemporalContext frames,
    last_step and the hysteresis streak are per-request evidence and must
    cold-start exactly like a fresh process."""
    monkeypatch.delenv("SPLICE_NO_PERSIST", raising=False)
    shm = tmp_path / "persist.shm"
    state = tmp_path / "conductor.json"
    with Tier2ShmClient.create(shm):
        w1 = Tier2Worker(shm, ARTIFACTS_H13, backend="cpu", state_path=state)
        try:
            hist = w1.engine.history
            hist.frames[:] = np.linspace(0, 1, hist.frames.size, dtype=np.float32).reshape(hist.frames.shape)
            hist.last_step = 41
            w1.last_step = 41
            w1.hyst.streak = 1
            w1.epoch = 7
            w1._save_state()
        finally:
            w1.close()
        assert state.is_file()
        doc = json.loads(state.read_text())
        assert "frames" not in doc and "streak" not in doc and "last_step" not in doc

        w2 = Tier2Worker(shm, ARTIFACTS_H13, backend="cpu", state_path=state)
        try:
            assert w2.epoch == 7
            assert not w2.engine.history.frames.any()
            assert w2.engine.history.last_step == 0
            assert w2.last_step == 0
            assert w2.hyst.streak == 0
        finally:
            w2.close()


def test_worker_state_rejects_foreign_or_corrupt_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPLICE_NO_PERSIST", raising=False)
    shm = tmp_path / "badstate.shm"
    state = tmp_path / "conductor.json"
    with Tier2ShmClient.create(shm):
        for doc in ('{"version":99,"frames":[]}', '{"version":1,"frames":"nope"}', "not json"):
            state.write_text(doc)
            w = Tier2Worker(shm, ARTIFACTS_H13, backend="cpu", state_path=state)
            try:
                assert not w.engine.history.frames.any()
                assert w.engine.history.last_step == 0
                assert w.hyst.streak == 0
                assert w.epoch == 1
            finally:
                w.close()


def test_worker_persist_opt_out_and_explicit_disable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shm = tmp_path / "optout.shm"
    with Tier2ShmClient.create(shm):
        # SPLICE_NO_PERSIST=1 (set suite-wide by conftest) disables the
        # fingerprinted default path entirely.
        w = Tier2Worker(shm, ARTIFACTS_H13, backend="cpu")
        try:
            assert w.state_path is None
        finally:
            w.close()
        # persist=False does the same even with the env cleared.
        monkeypatch.delenv("SPLICE_NO_PERSIST", raising=False)
        monkeypatch.setenv("SPLICE_STATE_DIR", str(tmp_path / "state"))
        w = Tier2Worker(shm, ARTIFACTS_H13, backend="cpu", persist=False)
        try:
            assert w.state_path is None
        finally:
            w.close()
        # Default-on resolves the fingerprinted path under the state root.
        w = Tier2Worker(shm, ARTIFACTS_H13, backend="cpu")
        try:
            assert w.state_path is not None
            assert w.state_path.parent == tmp_path / "state"
            assert w.state_path.name.startswith("conductor-")
        finally:
            w.close()


def _write_plugin(tmp_path: Path, body: str) -> Path:
    plugin = tmp_path / "my_advisory.py"
    plugin.write_text(body)
    return plugin


_PLUGIN = """\
from tier2_ane.shm_bridge import Tier2Advisory, TIER2_BACKEND_CPU_REF
CALLS = []
class Engine:
    backend_kind = TIER2_BACKEND_CPU_REF
    jobs_per_inference = 0
    def infer_snapshot(self, snap, *, ttl_steps, epoch):
        CALLS.append((snap.latest_step, ttl_steps, epoch))
        return Tier2Advisory(
            issued_step=snap.latest_step,
            valid_until_step=snap.latest_step + ttl_steps,
            issued_timestamp_ns=1, ane_exec_us=0.0,
            proactive_spiral_prob=0.1, spiral_prob_h8=0.42, spiral_prob_h16=0.43,
            preemptive_action=0, recommended_moe_k=6, eq4_rescale_enabled=0,
            eq4_alpha_hint=0.0, moe_difficulty_score=0.5,
            recommended_phase_route=0, route_confidence=0.7,
            backend_kind=TIER2_BACKEND_CPU_REF, worker_alive_epoch=epoch)
    def close(self):
        CALLS.append("closed")
def create_engine(*, backend):
    CALLS.append(("backend", backend))
    return Engine()
"""


def test_model_module_plugin_supplies_the_engine(tmp_path: Path) -> None:
    plugin = _write_plugin(tmp_path, _PLUGIN)
    path = tmp_path / "plug.shm"
    with Tier2ShmClient.create(path) as page:
        worker = Tier2Worker(path, model_module=plugin, backend="cpu", ttl_steps=9)
        try:
            page.push_telemetry_window(np.zeros((16, 8), dtype=np.float32), 3)
            assert worker.step_once()
            adv = page.poll_advisory(3)
            assert adv is not None
            assert adv.spiral_prob_h8 == pytest.approx(0.42)
            assert adv.recommended_moe_k == 6
            calls = sys.modules["tier2_model_plugin"].CALLS
            assert calls[:1] == [("backend", "cpu")]
            assert calls[1] == (3, 9, 1)
        finally:
            worker.close()
        assert sys.modules["tier2_model_plugin"].CALLS[-1] == "closed"


def test_model_module_needs_create_engine(tmp_path: Path) -> None:
    plugin = _write_plugin(tmp_path, "X = 1\n")
    with Tier2ShmClient.create(tmp_path / "a.shm"):
        with pytest.raises(ValueError, match="create_engine"):
            Tier2Worker(tmp_path / "a.shm", model_module=plugin)


def test_model_module_engine_must_satisfy_the_contract(tmp_path: Path) -> None:
    plugin = _write_plugin(tmp_path, "def create_engine(*, backend): return object()\n")
    with Tier2ShmClient.create(tmp_path / "b.shm"):
        with pytest.raises(ValueError, match="lacks infer_snapshot"):
            Tier2Worker(tmp_path / "b.shm", model_module=plugin)


def test_worker_needs_exactly_one_engine_source(tmp_path: Path) -> None:
    plugin = _write_plugin(tmp_path, _PLUGIN)
    with Tier2ShmClient.create(tmp_path / "c.shm"):
        with pytest.raises(ValueError, match="exactly one"):
            Tier2Worker(tmp_path / "c.shm")
        with pytest.raises(ValueError, match="exactly one"):
            Tier2Worker(tmp_path / "c.shm", ARTIFACTS_H13, model_module=plugin)


def test_cost_veto_only_bypasses_losing_speculative_proposals():
    """The causal cost veto must ONLY ever bypass a losing spec path: it never
    fires on monolith (draft_k=0, no proposal to veto) and never fires below the
    confidence threshold."""
    from tier2_ane.shm_bridge import TIER2_ACTION_DISABLE_SPEC, TIER2_ACTION_NONE
    from tier2_ane.trajectories import decide_cost_veto

    assert decide_cost_veto(0.95, 4) == TIER2_ACTION_DISABLE_SPEC  # confident, proposal live
    assert decide_cost_veto(0.95, 0) == TIER2_ACTION_NONE          # no proposal to veto
    assert decide_cost_veto(0.79, 4) == TIER2_ACTION_NONE          # under threshold
    assert decide_cost_veto(0.0, 4) == TIER2_ACTION_NONE           # untrained


def test_cost_veto_margin_gate():
    """Live-margin floor: the draft's weakest proposal under the calibrated
    tripwire vetoes the spec round (margin-live-qwen3 receipt, net +11 bypass).
    Absent margins leave the learned-head rule untouched."""
    from tier2_ane.shm_bridge import TIER2_ACTION_DISABLE_SPEC, TIER2_ACTION_NONE
    from tier2_ane.trajectories import decide_cost_veto, VETO_MARGIN_MIN_FLOOR

    assert decide_cost_veto(0.0, 4, VETO_MARGIN_MIN_FLOOR - 0.01) == TIER2_ACTION_DISABLE_SPEC
    assert decide_cost_veto(0.0, 4, VETO_MARGIN_MIN_FLOOR + 0.01) == TIER2_ACTION_NONE
    assert decide_cost_veto(0.0, 0, 0.0) == TIER2_ACTION_NONE  # monolith: no veto ever
    assert decide_cost_veto(0.79, 4, None) == TIER2_ACTION_NONE  # margins absent: head rule only


def test_missing_veto_head_never_fires():
    """A pre-veto package (veto_weight None) must be indistinguishable from the
    baseline conductor: veto_logit returns None and the advisory falls back to
    the heuristic preemptive path exactly."""
    from tier2_ane.model import TemporalBlock
    import numpy as np

    blk = TemporalBlock(
        mu=np.zeros(8, np.float32), sd=np.ones(8, np.float32),
        projection=np.zeros((1024, 1024), np.float32),
        readout=np.zeros((7, 4096), np.float32), bias=np.zeros(7, np.float32),
    )
    h = np.zeros((64, 1024), np.float32)
    assert blk.veto_logit(h) is None


def test_telemetry_outcome_and_margin_fields_roundtrip(tmp_path):
    """offered_last/matched_last/zero_match_run/margin_last must cross the
    seqlock byte-identically; margin_proposals_n==0 must read as 'absent'
    (empty tuple), never as a zero-confidence signal."""
    from tier2_ane.shm_bridge import Tier2ShmClient

    path = tmp_path / 'outcome.shm'
    with Tier2ShmClient.create(path) as page:
        page.push_telemetry_window(
            np.zeros((16, 8), np.float32), 7,
            offered_last=8, matched_last=3, zero_match_run=0,
            margin_last=(0.9, 0.4, 0.7, 0.2, 0.1, 0.8, 0.6, 0.5),
        )
        snap = page.read_telemetry_window()
        assert snap.offered_last == 8 and snap.matched_last == 3
        assert snap.zero_match_run == 0
        assert snap.margin_proposals_n == 8
        assert snap.margin_last == pytest.approx((0.9, 0.4, 0.7, 0.2, 0.1, 0.8, 0.6, 0.5))
        # No margins supplied -> n=0 -> empty tuple (absent, not low confidence)
        page.push_telemetry_window(np.zeros((16, 8), np.float32), 8, offered_last=4, matched_last=0)
        snap2 = page.read_telemetry_window()
        assert snap2.margin_proposals_n == 0 and snap2.margin_last == ()
        assert snap2.offered_last == 4 and snap2.matched_last == 0


def test_trained_veto_head_emits_disable_spec():
    """A veto head wired through infer_window drives DISABLE_SPEC via the
    decide_cost_veto gate — strictly lossless (no token guessing)."""
    from tier2_ane.model import TemporalBlock
    import numpy as np

    readout = np.zeros((7, 4096), np.float32)
    blk = TemporalBlock(
        mu=np.zeros(8, np.float32), sd=np.ones(8, np.float32),
        projection=np.zeros((1024, 1024), np.float32),
        readout=readout, bias=np.zeros(7, np.float32),
        veto_weight=np.ones((1, 4096), np.float32) * 10.0,
        veto_bias=np.zeros(1, np.float32),
    )
    h = np.ones((64, 1024), np.float32)
    assert blk.veto_logit(h) is not None
    assert blk.veto_logit(h) > 0.0


def _veto_pkg(tmp_path: Path, *, veto_bias: float | None) -> Path:
    """Minimal CPU-runnable Tier2 package; veto_bias None = pre-temporal package
    (the margin lever does not need a temporal block)."""
    from tier2_ane.model import TemporalBlock, TemporalNeuralController
    import numpy as np

    temporal = None if veto_bias is None else TemporalBlock(
        mu=np.zeros(8, np.float32), sd=np.ones(8, np.float32),
        projection=np.zeros((1024, 1024), np.float32),
        readout=np.zeros((7, 4096), np.float32), bias=np.zeros(7, np.float32),
        veto_weight=np.zeros((1, 4096), np.float32),
        veto_bias=np.array([veto_bias], np.float32),
    )
    model = TemporalNeuralController(
        W1=np.zeros((256, 256), np.float32), W2=np.zeros((256, 256), np.float32),
        W3=np.zeros((256, 256), np.float32),
        feat_mean=np.zeros(8, np.float32), feat_std=np.ones(8, np.float32),
        temporal=temporal,
    )
    model.save(tmp_path / "weights.npz")
    return tmp_path


def _snapshot_with_margins(path: Path, margins: tuple, draft_k_cur: int = 4):
    from tier2_ane.shm_bridge import Tier2ShmClient
    import numpy as np

    client = Tier2ShmClient.create(path)
    try:
        client.push_telemetry_window(
            np.zeros((16, 8), np.float32), 1,
            draft_k_cur=draft_k_cur, margin_last=margins)
        return client.read_telemetry_window()
    finally:
        client.close()


def test_margin_floor_drives_disable_spec_through_infer_snapshot(tmp_path):
    """The shipped margin lever: a snapshot whose min per-proposal margin is
    under VETO_MARGIN_MIN_FLOOR turns the advisory's preemptive_action into
    DISABLE_SPEC through infer_snapshot — no veto head required (agent)."""
    from tier2_ane.ane_runtime import Tier2NeuralEngine
    from tier2_ane.shm_bridge import TIER2_ACTION_DISABLE_SPEC

    engine = Tier2NeuralEngine(_veto_pkg(tmp_path / "pkg", veto_bias=None), backend="cpu")
    snap = _snapshot_with_margins(tmp_path / "lo.shm", (0.05, 0.9, 0.8))
    adv = engine.infer_snapshot(snap, ttl_steps=4, epoch=1)
    assert adv.preemptive_action == TIER2_ACTION_DISABLE_SPEC

    # Above the floor the lever is inert: no DISABLE_SPEC from margins.
    snap2 = _snapshot_with_margins(tmp_path / "hi.shm", (0.9, 0.8, 0.7))
    adv2 = engine.infer_snapshot(snap2, ttl_steps=4, epoch=1)
    assert adv2.preemptive_action != TIER2_ACTION_DISABLE_SPEC
    engine.close()


def test_trained_veto_head_drives_disable_spec_through_infer_snapshot(tmp_path):
    """A trained veto head (veto_bias +20 -> veto_prob ~1) fires DISABLE_SPEC
    through infer_snapshot with margins absent (agent)."""
    from tier2_ane.ane_runtime import Tier2NeuralEngine
    from tier2_ane.shm_bridge import TIER2_ACTION_DISABLE_SPEC

    engine = Tier2NeuralEngine(_veto_pkg(tmp_path / "pkg", veto_bias=20.0), backend="cpu")
    snap = _snapshot_with_margins(tmp_path / "spec.shm", ())
    adv = engine.infer_snapshot(snap, ttl_steps=4, epoch=1)
    assert adv.preemptive_action == TIER2_ACTION_DISABLE_SPEC

    # Monolith step (draft_k_cur=0): the veto can never fire.
    snap2 = _snapshot_with_margins(tmp_path / "mono.shm", (), draft_k_cur=0)
    adv2 = engine.infer_snapshot(snap2, ttl_steps=4, epoch=1)
    assert adv2.preemptive_action != TIER2_ACTION_DISABLE_SPEC
    engine.close()


def test_tier2_engine_hailo_usb_backend_and_fail_open_to_cpu(tmp_path: Path, monkeypatch):
    from tier2_ane.hailo import FakeHailoRuntime, HailoUnavailable, tile_manifest
    from tier2_ane.shm_bridge import (
        TIER2_BACKEND_HAILO_10H_USB,
        TIER2_HDR_FLAG_ANE_HARDWARE,
    )

    pkg = tmp_path / "hailo_pkg"
    pkg.mkdir()
    rng = np.random.default_rng(7)
    w1 = (rng.standard_normal((256, 256)) * 0.05).astype(np.float32)
    w2 = (rng.standard_normal((256, 256)) * 0.05).astype(np.float32)
    w3 = (rng.standard_normal((256, 256)) * 0.05).astype(np.float32)
    model = TemporalNeuralController(
        W1=w1,
        W2=w2,
        W3=w3,
        feat_mean=np.zeros(8, np.float32),
        feat_std=np.ones(8, np.float32),
        temporal=None,
    )
    model.enforce_invariants()
    model.save(pkg / "weights.npz")
    w1_t = np.ascontiguousarray(model.W1.T, dtype=np.float16)
    hef = b"fake-tier2-hef"
    (pkg / "tile.hef").write_bytes(hef)
    (pkg / "tile.json").write_text(json.dumps(tile_manifest(w1_t, hef)))

    x = (rng.standard_normal(256) * 0.5).astype(np.float16)
    x[255] = np.float16(1.0)
    logits_cpu, _ = model.forward_raw(x.astype(np.float32)[None, :], quantize_fp16=False)
    logits_cpu = logits_cpu[0]

    # Explicit hailo-usb runs W1.T on Hailo + ReLU/W2/W3 on host and matches CPU reference.
    fake_rt = FakeHailoRuntime(w1_t, device_ids=["usb/002:005"], unplug_after=2)
    monkeypatch.setattr("tier2_ane.ane_runtime.ane_device_available", lambda: False)
    engine = Tier2NeuralEngine(pkg, backend="hailo-usb", hailo_rt=fake_rt)
    try:
        assert engine.backend_kind == TIER2_BACKEND_HAILO_10H_USB
        assert engine.jobs_per_inference == 1
        logits_hailo, _, jobs1 = engine.forward_vector(x)
        assert jobs1 == 1 and logits_hailo.shape == (8,) and np.isfinite(logits_hailo).all()
        np.testing.assert_allclose(logits_hailo, logits_cpu, atol=1e-2)
        # Second call triggers simulated USB unplug -> fails open cleanly to CPU!
        logits2, _, jobs2 = engine.forward_vector(x)
        assert jobs2 == 0 and engine.backend_kind == TIER2_BACKEND_CPU_REF
        np.testing.assert_allclose(logits2, logits_cpu, atol=1e-5)
    finally:
        engine.close()

    # Auto mode selects hailo-usb when ANE is absent and Hailo USB + pack are present.
    fake_rt2 = FakeHailoRuntime(w1_t, device_ids=["usb/002:005"])
    monkeypatch.setattr("tier2_ane.ane_runtime.hailo_usb_available", lambda **_kw: True)
    with Tier2NeuralEngine(pkg, backend="auto", hailo_rt=fake_rt2) as auto_eng:
        assert auto_eng.backend_kind == TIER2_BACKEND_HAILO_10H_USB

    # Temporal package refuses explicit hailo-usb and falls back to CPU in auto without touching USB.
    temp_pkg = _veto_pkg(tmp_path / "temporal_pkg", veto_bias=0.0)
    temp_w = np.ascontiguousarray(
        TemporalNeuralController.load(temp_pkg / "weights.npz").W1.T, dtype=np.float16
    )
    (temp_pkg / "tile.hef").write_bytes(hef)
    (temp_pkg / "tile.json").write_text(json.dumps(tile_manifest(temp_w, hef)))
    untouched_rt = FakeHailoRuntime(temp_w, device_ids=["usb/002:005"])
    with pytest.raises(HailoUnavailable, match="temporal"):
        Tier2NeuralEngine(temp_pkg, backend="hailo-usb", hailo_rt=untouched_rt)
    with Tier2NeuralEngine(temp_pkg, backend="auto", hailo_rt=untouched_rt) as temp_auto:
        assert temp_auto.backend_kind == TIER2_BACKEND_CPU_REF
        assert temp_auto.jobs_per_inference == 0
    assert untouched_rt.calls == 0

    # Tier2Worker clears TIER2_HDR_FLAG_ANE_HARDWARE in SHM when hailo-usb degrades to CPU.
    shm_path = tmp_path / "hailo_worker.shm"
    producer = Tier2ShmClient.create(shm_path)
    fake_rt3 = FakeHailoRuntime(w1_t, device_ids=["usb/002:005"], unplug_after=2)
    monkeypatch.setattr("tier2_ane.worker.Tier2NeuralEngine", lambda p, backend="auto": Tier2NeuralEngine(
        p, backend=backend, hailo_rt=fake_rt3,
    ))
    worker = Tier2Worker(shm_path, pkg, backend="hailo-usb", persist=False)
    def _hdr_flags() -> int:
        return int(producer._reg.header.flags)

    try:
        assert bool(_hdr_flags() & TIER2_HDR_FLAG_ANE_HARDWARE) is True
        producer.push_telemetry_window(np.zeros((16, 8), np.float32), 1)
        assert worker.step_once() is True
        assert bool(_hdr_flags() & TIER2_HDR_FLAG_ANE_HARDWARE) is True
        producer.push_telemetry_window(np.zeros((16, 8), np.float32), 2)
        assert worker.step_once() is True
        assert worker.engine.backend_kind == TIER2_BACKEND_CPU_REF
        assert bool(_hdr_flags() & TIER2_HDR_FLAG_ANE_HARDWARE) is False
    finally:
        worker.close()
        producer.close()

    # Invalid backend name is rejected cleanly.
    with pytest.raises(ValueError, match="backend"):
        Tier2NeuralEngine(pkg, backend="bogus")
