"""Cross-lane parity test verifying hccomposer.npu_control matches tier2_ane specs with zero cross-lane imports."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT / "layer-splice" / "tier2-ane"), str(_ROOT / "composer" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hccomposer import npu_control
from tier2_ane import coda, coda_evict, tree_pruner, watchdog_recovery


def test_npu_control_constants_match_tier2_ane_hef_contracts():
    # Invention #1: coda_kv_scorer.hef
    assert npu_control.CODA_KV_SLOT == coda_evict.DEFAULT_CODA_HUB_SLOT
    assert npu_control.CODA_KV_PAGES == coda.CODA_KV_PAGES
    assert npu_control.CODA_KV_FEAT_DIM == coda.CODA_KV_FEAT_DIM

    # Invention #2: draft_tree_pruner.hef
    assert npu_control.TREE_PRUNER_SLOT == tree_pruner.TREE_PRUNER_SLOT
    assert npu_control.TREE_MAX_BRANCHES == tree_pruner.TREE_MAX_BRANCHES
    assert npu_control.TREE_FEAT_DIM == tree_pruner.TREE_FEAT_DIM
    assert npu_control.TREE_PRUNER_SOURCES == tree_pruner.TREE_PRUNER_SOURCES

    # Invention #5: tier2_temporal_arbiter.hef
    assert npu_control.ARBITER_SLOT == watchdog_recovery.ARBITER_SLOT
    assert npu_control.ARBITER_FRAMES == watchdog_recovery.ARBITER_FRAMES
    assert npu_control.ARBITER_FEAT_DIM == watchdog_recovery.ARBITER_FEAT_DIM
    assert npu_control.ARBITER_OUT_DIM == watchdog_recovery.ARBITER_OUT_DIM


def test_coda_cpu_scorer_and_tree_featurizer_match_tier2_ane_exactly():
    rng = np.random.default_rng(20261231)
    kv_feats = rng.uniform(-1.0, 2.0, (32, coda.CODA_KV_FEAT_DIM)).astype(np.float32)
    np.testing.assert_allclose(
        npu_control.cpu_score_kv_features(kv_feats),
        coda_evict.cpu_score_kv_features(kv_feats),
        atol=1e-6,
    )

    t2_branches = [
        tree_pruner.CandidateBranch(
            branch_id=i,
            parent_id=None if i < 2 else i - 2,
            token_id=1000 + i * 7,
            source=tree_pruner.TREE_PRUNER_SOURCES[i % 4],
            log_prob=-0.25 * (i % 5 + 1),
            depth=i // 2,
            prefix_match_len=i % 6,
            token_recurrence=float(i % 4),
            local_entropy=0.8 + 0.1 * (i % 3),
            sibling_rank=i % 3,
            parent_score=-0.4 * (i // 2),
            length_ratio=0.6,
        )
        for i in range(16)
    ]
    hc_branches = [npu_control.BranchCandidate.coerce(b, idx) for idx, b in enumerate(t2_branches)]
    f_t2 = tree_pruner.featurize_candidate_branches(t2_branches, context_entropy=1.35, accept_ema=0.62)
    f_hc = npu_control.featurize_candidate_branches(hc_branches, context_entropy=1.35, accept_ema=0.62)
    assert f_hc.shape == f_t2.shape == (16, tree_pruner.TREE_FEAT_DIM)
    np.testing.assert_allclose(f_hc, f_t2, atol=1e-6)


def test_composer_npu_modules_have_zero_cross_lane_imports():
    forbidden = {"tier2_ane", "xkv", "specfabric"}
    for rel in (
        "composer/src/hccomposer/npu_control.py",
        "composer/src/hccomposer/npu_router.py",
        "composer/src/hccomposer/fleet_mesh.py",
        "composer/src/hccomposer/cli.py",
    ):
        tree = ast.parse((_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, (rel, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, (rel, node.module)
