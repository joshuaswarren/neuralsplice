"""Cross-lane integration tests: real NpuDegenerationWatchdog <-> hccomposer hooks."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TIER2_DIR = REPO_ROOT / "layer-splice" / "tier2-ane"
COMPOSER_SRC = REPO_ROOT / "composer" / "src"

for _p in (TIER2_DIR, COMPOSER_SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hccomposer.reward_swap import Measurement, select
from hccomposer.staircut import StairTable, best_cut
from tier2_ane.watchdog_recovery import (
    ARBITER_OUT_DIM,
    NpuDegenerationWatchdog,
    RecoveryAction,
    StreamHealthSnapshot,
    WatchdogConfig,
)


class _StubHubClient:
    def __init__(self, logits_fn) -> None:
        self._logits_fn = logits_fn

    def hub_infer(self, slot: str, payload: bytes | np.ndarray, *, timeout_ms: int | None = None) -> tuple[bytes, int]:
        return self._logits_fn(slot, payload, timeout_ms)


def _pack_logits(*, h8: float = -1.5, h16: float = -1.5, hloop: float = -0.5, hveto: float = -0.5) -> bytes:
    arr = np.array(
        [1.0, 0.2, -0.3, -0.5, 0.1, 0.2, 1.0, 0.4, h8, h16, hloop, hveto, 1.0, -0.2, -0.4, -0.5],
        dtype="<f4",
    )
    assert arr.shape == (ARBITER_OUT_DIM,)
    return arr.tobytes()


def _snapshot(step: int, *, request_id: str) -> StreamHealthSnapshot:
    feats = (0.05 + step * 0.001, 4.0, 0.7, 1.2, 1.2, 0.2, 1.0, 0.02)
    return StreamHealthSnapshot(
        step=step,
        features=feats,
        recent_tokens=(101, 102, 103, 104, 105, 106, 107, 108 + step),
        draft_k=4,
        temperature=0.7,
        request_id=request_id,
    )


def _fp32(*values: float) -> bytes:
    return struct.pack(f">{len(values)}f", *values)


def test_real_watchdog_integrates_with_reward_swap_and_staircut_across_reset() -> None:
    ref = _fp32(1.0, -0.0, 4.0)
    lossy = _fp32(1.0000001192092896, -0.0, 4.0)
    engines = [
        Measurement("draft-fast", latency_s=1.0, vram_bytes=4, output=ref),
        Measurement("flagship", latency_s=2.0, vram_bytes=12, output=ref),
        Measurement("lossy-flagship", latency_s=0.5, vram_bytes=2, output=lossy),
    ]
    table = StairTable(((8, 75.5), (16, 74.4), (24, 83.1), (32, 87.8)))
    q = tuple([0.9] * 15 + [0.05] * 5)

    wd = NpuDegenerationWatchdog(
        _StubHubClient(lambda s, p, t: (_pack_logits(h8=2.5), 1200)),
        config=WatchdogConfig(min_streak=2),
    )

    # Step 0 (streak=1): NONE -> normal Pareto selection and normal 15-node StairCut.
    d0 = wd.observe(_snapshot(0, request_id="req-old"))
    assert d0.action == RecoveryAction.NONE
    base_verdict = select(engines, reference_output=ref, reward="latency", recovery=wd, flagship_name="flagship")
    assert base_verdict.chosen == "draft-fast"
    assert base_verdict.frontier == ("draft-fast",)
    assert best_cut(q, table, 5.0, 3.0, recovery=wd).kept == 15

    # Step 1 (streak=2, acute h8): FAILOVER_FLAGSHIP -> swaps to verified flagship without
    # polluting Pareto frontier, rejects lossy flagship, and cuts StairCut draft width to 0.
    d1 = wd.observe(_snapshot(1, request_id="req-old"))
    assert d1.action == RecoveryAction.FAILOVER_FLAGSHIP

    for rec in (d1, wd):
        swapped = select(engines, reference_output=ref, reward="latency", recovery=rec, flagship_name="flagship")
        assert swapped.chosen == "flagship"
        assert swapped.frontier == ("draft-fast",)
        assert "flagship" not in swapped.rejected
        assert swapped.rejected["lossy-flagship"] == "0-ULP parity"

        blocked = select(engines, reference_output=ref, reward="latency", recovery=rec, flagship_name="lossy-flagship")
        assert blocked.chosen == "draft-fast"
        assert blocked.rejected["lossy-flagship"] == "0-ULP parity"

        cut = best_cut(q, table, 5.0, 3.0, recovery=rec)
        assert cut.kept == 0 and cut.rows == 1 and cut.sum_q == 0.0

    # After reset(): stale FAILOVER_FLAGSHIP is cleared for both reward_swap and staircut.
    wd.reset("req-new")
    after_reset = select(engines, reference_output=ref, reward="latency", recovery=wd, flagship_name="flagship")
    assert after_reset.chosen == "draft-fast"
    assert after_reset.frontier == ("draft-fast",)
    assert after_reset.rejected["flagship"] == "dominated"
    assert best_cut(q, table, 5.0, 3.0, recovery=wd).kept == 15
