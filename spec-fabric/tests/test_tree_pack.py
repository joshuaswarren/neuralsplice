"""Bit-parity regression and benchmark tests for speculative draft-tree packing."""

from __future__ import annotations

import numpy as np
import pytest

from specfabric.bench_tree_pack import bench_shared_prefix_batch, bench_single_tree
from specfabric.spec_tree import PrunedTree, TreeCost, TreeNode, build_spec_tree
from specfabric.tree_pack import (
    bit_exact_tree_attention,
    build_batch_attention_mask,
    build_tree_attention_mask,
    compact_tree_kv,
    pack_draft_tree,
    pack_draft_tree_batch,
    packed_batch_tree_attention,
    packed_tree_attention,
    serial_chain_attention,
    verify_packed_tree_greedy,
    verify_packed_tree_stochastic,
)


def _branching_tree(max_nodes: int = 12):
    tables = {
        (): ((10, 0.55), (20, 0.35), (30, 0.10)),
        (10,): ((11, 0.60), (12, 0.30)),
        (20,): ((21, 0.70), (22, 0.25)),
        (10, 11): ((111, 0.80), (112, 0.15)),
        (10, 12): ((121, 0.75),),
        (20, 21): ((211, 0.85), (212, 0.10)),
        (20, 22): ((221, 0.65),),
    }
    cost = TreeCost(
        fixed_cost=1.0,
        row_cost=0.01,
        expand_cost=0.0,
        max_nodes=max_nodes,
        max_depth=4,
        max_expansions=16,
        branch_width=3,
    )
    return build_spec_tree(lambda prefix: tables.get(prefix, ()), cost=cost)


# ---------------------------------------------------------------------------
# 1. Packing invariants, uint64 ancestor bitmasks & batch block-diagonality
# ---------------------------------------------------------------------------


def test_pack_draft_tree_topological_and_bitmask_invariants() -> None:
    tree = _branching_tree(max_nodes=12)
    packed = pack_draft_tree(tree, root_token=99, base_pos=128)

    assert packed.packed_rows == len(tree.nodes)
    assert packed.tokens[0] == 99
    assert packed.parent_indices[0] == -1
    assert packed.position_ids[0] == 128
    assert packed.fits_uint64_mask is True
    assert packed.row_reduction_ratio > 1.5
    assert packed.expected_tree_tokens() > packed.expected_best_chain_tokens()

    mask = build_tree_attention_mask(packed, additive=False)
    assert mask.shape == (packed.packed_rows, packed.packed_rows)

    for slot in range(packed.packed_rows):
        if slot > 0:
            assert 0 <= packed.parent_indices[slot] < slot
            assert packed.depths[slot] == packed.depths[packed.parent_indices[slot]] + 1
        assert packed.position_ids[slot] == 128 + packed.depths[slot]
        ancestors = set(packed.path_to(slot))
        for j in range(packed.packed_rows):
            expected = j in ancestors
            assert packed.is_ancestor(j, slot) is expected
            assert bool(mask[slot, j]) is expected


@pytest.mark.parametrize("n", [64, 65, 72, 73, 129])
def test_wide_tree_mask_matches_parent_paths(n: int) -> None:
    # Two interleaved chains: later rows have ancestors on both sides of
    # the uint64 boundary but never attend to the other branch.
    nodes = [TreeNode(0, -1, 0, 1.0)]
    for slot in range(1, n):
        parent = max(0, slot - 2)
        nodes.append(TreeNode(slot, parent, nodes[parent].depth + 1, 0.5))
    wide = PrunedTree(nodes, 0, 0, False)
    batch = pack_draft_tree_batch([(wide, 0, 128), (_branching_tree(8), 1, 128)])
    expected = np.zeros((batch.total_rows, batch.total_rows), dtype=np.bool_)

    for start, tree in zip(batch.slot_offsets, batch.local_trees):
        for slot in range(tree.packed_rows):
            expected[start + slot, start + np.asarray(tree.path_to(slot))] = True

    mask = build_tree_attention_mask(batch.local_trees[0])
    assert mask.dtype == np.bool_
    np.testing.assert_array_equal(mask, expected[:n, :n])
    np.testing.assert_array_equal(build_batch_attention_mask(batch), expected)
    additive = build_batch_attention_mask(batch, additive=True)
    assert additive.dtype == np.float32
    np.testing.assert_array_equal(additive, np.where(expected, np.float32(0), np.float32(-np.inf)))
    np.testing.assert_array_equal(
        build_tree_attention_mask(batch.local_trees[0], additive=True), additive[:n, :n]
    )


def test_pack_draft_tree_batch_block_diagonal_isolation() -> None:
    t0 = _branching_tree(max_nodes=8)
    t1 = _branching_tree(max_nodes=12)
    batch = pack_draft_tree_batch([(t0, 1, 64), (t1, 2, 192)])

    assert batch.batch_size == 2
    assert batch.slot_offsets == (0, len(t0.nodes), len(t0.nodes) + len(t1.nodes))
    assert batch.total_rows == len(t0.nodes) + len(t1.nodes)
    assert batch.row_reduction_ratio > 1.3

    mask = build_batch_attention_mask(batch, additive=False)
    n0 = len(t0.nodes)
    # Zero cross-request attention leakage in either off-diagonal block.
    assert not mask[:n0, n0:].any()
    assert not mask[n0:, :n0].any()
    assert np.array_equal(mask[:n0, :n0], build_tree_attention_mask(batch.local_trees[0]))
    assert np.array_equal(mask[n0:, n0:], build_tree_attention_mask(batch.local_trees[1]))


# ---------------------------------------------------------------------------
# 2. Bit-parity & numerical equivalence vs serial chain attention
# ---------------------------------------------------------------------------


def test_packed_tree_attention_parity_and_single_prefix_read() -> None:
    tree = _branching_tree(max_nodes=12)
    packed = pack_draft_tree(tree, root_token=99, base_pos=64)
    h, n, d, s_pre = 4, packed.packed_rows, 64, 64

    rng = np.random.default_rng(123)
    q = rng.standard_normal((h, n, d), dtype=np.float32) * 0.2
    k = rng.standard_normal((h, n, d), dtype=np.float32) * 0.2
    v = rng.standard_normal((h, n, d), dtype=np.float32) * 0.2
    kp = rng.standard_normal((h, s_pre, d), dtype=np.float32) * 0.2
    vp = rng.standard_normal((h, s_pre, d), dtype=np.float32) * 0.2

    serial_counts: dict[str, int] = {}
    packed_counts: dict[str, int] = {}
    out_serial = serial_chain_attention(q, k, v, kp, vp, packed, read_counter=serial_counts)
    out_packed = packed_tree_attention(q, k, v, kp, vp, packed, read_counter=packed_counts)
    out_exact = bit_exact_tree_attention(q, k, v, kp, vp, packed)

    # Prefix KV is read ONCE in packed mode vs once per leaf chain in serial mode.
    assert serial_counts["prefix_kv_reads"] == len(packed.leaf_paths())
    assert serial_counts["prefix_kv_reads"] >= 4
    assert packed_counts["prefix_kv_reads"] == 1
    assert packed_counts["query_rows"] == packed.packed_rows
    assert serial_counts["query_rows"] == packed.unpacked_chain_rows

    # Numerical parity across every single node and head.
    assert np.allclose(out_packed, out_serial, atol=1e-5, rtol=1e-5)
    assert np.allclose(out_exact, out_serial, atol=1e-5, rtol=1e-5)

    # Perturbing a sibling node must produce ZERO change (0 ULP) on a non-descendant branch.
    leaf_a, leaf_b = packed.leaf_slots()[0], packed.leaf_slots()[-1]
    assert not packed.is_ancestor(leaf_b, leaf_a)
    k_pert = k.copy()
    v_pert = v.copy()
    k_pert[:, leaf_b, :] += 50.0
    v_pert[:, leaf_b, :] -= 50.0
    out_pert = packed_tree_attention(q, k_pert, v_pert, kp, vp, packed)
    assert np.array_equal(out_pert[:, leaf_a, :].view(np.uint32), out_packed[:, leaf_a, :].view(np.uint32))


def test_packed_batch_tree_attention_matches_per_request_serial() -> None:
    reqs = [(_branching_tree(max_nodes=7), 5, 48), (_branching_tree(max_nodes=10), 8, 48)]
    batch = pack_draft_tree_batch(reqs)
    h, total, d, s_pre = 4, batch.total_rows, 32, 48

    rng = np.random.default_rng(77)
    q = rng.standard_normal((h, total, d), dtype=np.float32) * 0.2
    k = rng.standard_normal((h, total, d), dtype=np.float32) * 0.2
    v = rng.standard_normal((h, total, d), dtype=np.float32) * 0.2
    kp = rng.standard_normal((h, s_pre, d), dtype=np.float32) * 0.2
    vp = rng.standard_normal((h, s_pre, d), dtype=np.float32) * 0.2

    batch_counts: dict[str, int] = {}
    out_batch = packed_batch_tree_attention(q, k, v, kp, vp, batch, read_counter=batch_counts)
    assert batch_counts["prefix_kv_reads"] == 1

    for req_idx, local in enumerate(batch.local_trees):
        s, e = batch.slot_offsets[req_idx], batch.slot_offsets[req_idx + 1]
        out_ref = serial_chain_attention(q[:, s:e, :], k[:, s:e, :], v[:, s:e, :], kp, vp, local)
        assert np.allclose(out_batch[:, s:e, :], out_ref, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. Greedy & lossless stochastic tree verification + bit-exact KV compaction
# ---------------------------------------------------------------------------


def test_greedy_tree_verify_accepts_sibling_branch_and_compacts_kv_bit_exact() -> None:
    tree = _branching_tree(max_nodes=12)
    packed = pack_draft_tree(tree, root_token=99, base_pos=32)

    # Target rejects top-1 (10) and picks runner-up sibling 20 -> 21 -> 211 -> bonus 777.
    slot_20 = packed.tokens.index(20)
    slot_21 = packed.tokens.index(21)
    slot_211 = packed.tokens.index(211)
    target_argmax = [0] * packed.packed_rows
    target_argmax[0] = 20
    target_argmax[slot_20] = 21
    target_argmax[slot_21] = 211
    target_argmax[slot_211] = 777

    verdict = verify_packed_tree_greedy(packed, target_argmax)
    assert verdict.accepted_tokens == (20, 21, 211)
    assert verdict.bonus_token == 777
    assert verdict.emitted_tokens == (20, 21, 211, 777)
    assert verdict.accepted_slots == (0, slot_20, slot_21, slot_211)
    assert verdict.compaction.dst_positions == (32, 33, 34, 35)

    # Bit-exact KV compaction: must equal serial prefix + accepted path KV byte-for-byte.
    rng = np.random.default_rng(9)
    kp = rng.standard_normal((2, 32, 16), dtype=np.float32)
    kt = rng.standard_normal((2, packed.packed_rows, 16), dtype=np.float32)
    compacted = compact_tree_kv(kp, kt, verdict.compaction)
    expected = np.concatenate([kp, kt[:, [0, slot_20, slot_21, slot_211], :]], axis=1)
    assert np.array_equal(compacted.view(np.uint32), expected.view(np.uint32))


def test_stochastic_tree_verify_is_exact_lossless_and_maximizes_acceptance() -> None:
    tree = _branching_tree(max_nodes=4)
    packed = pack_draft_tree(tree, root_token=99, base_pos=0)

    # Root has children (10, 20, ...). Evaluate exact distribution across a fine grid of u in [0, 1).
    p_root = {10: 0.30, 20: 0.45, 30: 0.10, 999: 0.15}
    p_other = {500: 1.0}
    target_probs = [p_root] + [p_other] * (packed.packed_rows - 1)

    n_grid = 2000
    emitted_first_counts: dict[int, int] = {k: 0 for k in p_root}
    accepted_first = 0
    for i in range(n_grid):
        u_vals = iter([(i + 0.5) / n_grid, 0.25, 0.25])
        verdict = verify_packed_tree_stochastic(packed, target_probs, lambda: next(u_vals))
        tok0 = verdict.emitted_tokens[0]
        emitted_first_counts[tok0] += 1
        if verdict.accepted_count >= 1:
            accepted_first += 1

    # Exact marginal distribution matches target p_root across every token.
    for tok, true_p in p_root.items():
        empirical_p = emitted_first_counts[tok] / n_grid
        assert empirical_p == pytest.approx(true_p, abs=2.0 / n_grid)

    # Tree acceptance probability equals sum of target probs on root's verified children,
    # strictly exceeding any single linear chain's first-token acceptance (0.30 or 0.45).
    child_mass = sum(p_root.get(packed.tokens[c], 0.0) for c in packed.children[0])
    assert accepted_first / n_grid == pytest.approx(child_mass, abs=2.0 / n_grid)
    assert child_mass >= 0.75


# ---------------------------------------------------------------------------
# 4. Matched ABBA benchmark harness verification
# ---------------------------------------------------------------------------


def test_matched_abba_benchmark_harness_measures_speedup_and_parity() -> None:
    single = bench_single_tree(prefix_len=1024, n_heads=4, head_dim=64, max_nodes=18, reps=5)
    batched = bench_shared_prefix_batch(
        batch_size=4, prefix_len=1024, n_heads=4, head_dim=64, max_nodes=12, reps=5
    )
    for res in (single, batched):
        assert res["parity_ok"] is True
        assert res["max_abs_diff"] < 1e-4
        assert res["prefix_kv_reads_after"] == 1
        assert res["prefix_kv_reads_before"] >= 4
        assert res["row_reduction_ratio"] > 1.5
        assert res["speedup"] is not None and res["speedup"] > 1.0
