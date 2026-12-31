"""Cross-lane integration test binding a real NpuSparseKvEvictor into hccomposer.kv_retire."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "layer-splice" / "tier2-ane"))
sys.path.insert(0, str(_ROOT / "composer" / "src"))

from hccomposer.kv_retire import rank_pages_for_retirement
from tier2_ane.coda import exact_topk, featurize_kv_pages
from tier2_ane.coda_evict import NpuSparseKvEvictor
from tier2_ane.horizon import WIDTH


def test_real_npu_evictor_satisfies_kv_retire_certified_and_override_contract(tmp_path: Path):
    rng = np.random.default_rng(123)
    n_pages = 64
    keys = rng.standard_normal((n_pages, WIDTH), dtype=np.float32)
    queries = rng.standard_normal((4, WIDTH), dtype=np.float32)
    feats = featurize_kv_pages(keys, queries, context_tokens=65536)

    # Permissive real evictor (zero protection, fallback enabled) pointing at absent socket.
    evictor = NpuSparseKvEvictor(
        sock_path=tmp_path / "absent.sock",
        sink_pages=0,
        recent_pages=0,
        allow_cpu_fallback=True,
    )

    # 1. Strict fallback_to_cpu=False fails closed to [] even with permissive injected evictor.
    assert rank_pages_for_retirement(keys=keys, queries=queries, fallback_to_cpu=False, evictor=evictor) == []

    # 2. Certified (keys, queries) path enforces caller sink/recent and matches exact_topk complement.
    retired = rank_pages_for_retirement(
        keys=keys,
        queries=queries,
        keep_ratio=0.25,
        sink_pages=4,
        recent_pages=8,
        fallback_to_cpu=True,
        evictor=evictor,
    )
    expected_middle = exact_topk(keys[4:56], queries, 4) + 4
    expected_hot = set(range(4)) | set(expected_middle.tolist()) | set(range(56, 64))
    assert retired == sorted(set(range(n_pages)) - expected_hot)
    assert evictor.sink_pages == 0 and evictor.recent_pages == 0

    # 3. Feature path also honors caller sink/recent overrides.
    retired_feats = rank_pages_for_retirement(
        feats,
        keep_ratio=0.25,
        sink_pages=4,
        recent_pages=8,
        fallback_to_cpu=True,
        evictor=evictor,
    )
    assert len(retired_feats) == 48
    assert all(4 <= p < 56 for p in retired_feats)
