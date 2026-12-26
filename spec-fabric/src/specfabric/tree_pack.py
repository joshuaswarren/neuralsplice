"""Speculative draft-tree batch packing and single-forward masked verification.

`spec_tree.build_spec_tree` constructs a cost-pruned branching draft tree, but
emitting only `best_chain()` discards sibling branches and verifying every
root-to-leaf chain serially re-reads the prefix KV cache and model weights once
per leaf path.

This module packs one `PrunedTree` (`pack_draft_tree`) or a heterogeneous batch
of concurrent requests' trees (`pack_draft_tree_batch`) into contiguous flat
buffers for a single masked target forward pass:

- Topological node layout (`parent[i] < i`) with exact RoPE `position_ids`
  (`base_pos + depth`) and CSR batch `slot_offsets`.
- Compact `uint64` ancestor bitmasks (`ancestor_masks[i] = ancestor_masks[parent] | (1 << i)`)
  for trees up to 64 nodes (directly consumable by Metal/Vulkan/CUDA tree-
  attention kernels in one shift-and-mask), plus general bitsets and
  block-diagonal batch masks with zero cross-request or sibling leakage.
- Single-pass masked tree attention (`packed_tree_attention` and
  `packed_batch_tree_attention`) that reads prefix K/V ONCE for the entire tree
  (or shared-prefix batch) instead of once per leaf chain, plus an optional MLX
  path (`packed_tree_attention_mlx`) when `mlx.core` is installed.
- Exact greedy (`verify_packed_tree_greedy`) and lossless optimal-coupling
  stochastic (`verify_packed_tree_stochastic`) tree verification, plus exact
  post-verify KV-cache compaction (`kv_compaction_plan` / `compact_tree_kv`).

Core packing and verification helpers use the Python standard library only;
NumPy / MLX are imported lazily inside the array attention helpers so
`spec-fabric` keeps zero mandatory install-time dependencies.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

from .spec_tree import PrunedTree

MAX_UINT64_TREE_NODES = 64


@dataclass(frozen=True)
class PackedDraftTree:
    """Single-request speculative draft tree packed in topological order.

    Slot 0 is the root anchor token at RoPE position ``base_pos`` (whose target
    logits predict depth-1 draft children). Each draft node ``i >= 1`` sits at
    ``base_pos + depths[i]`` with ``parent_indices[i] < i``.
    """

    tokens: tuple[int, ...]
    parent_indices: tuple[int, ...]
    depths: tuple[int, ...]
    position_ids: tuple[int, ...]
    children: tuple[tuple[int, ...], ...]
    ancestor_masks: tuple[int, ...]
    path_probs: tuple[float, ...]
    base_pos: int
    original_indices: tuple[int, ...]

    @property
    def packed_rows(self) -> int:
        return len(self.tokens)

    @property
    def num_draft_nodes(self) -> int:
        return max(0, len(self.tokens) - 1)

    @property
    def fits_uint64_mask(self) -> bool:
        return len(self.tokens) <= MAX_UINT64_TREE_NODES

    def leaf_slots(self) -> tuple[int, ...]:
        """Packed slot indices of all leaf nodes (nodes with no children)."""
        return tuple(i for i, ch in enumerate(self.children) if not ch)

    def path_to(self, slot: int) -> tuple[int, ...]:
        """Root-to-slot packed index path ``(0, ..., slot)``."""
        if not 0 <= slot < len(self.tokens):
            raise IndexError(f"slot {slot} out of range for {len(self.tokens)} nodes")
        rev: list[int] = []
        cur = slot
        while cur >= 0:
            rev.append(cur)
            cur = self.parent_indices[cur]
        return tuple(reversed(rev))

    def leaf_paths(self) -> tuple[tuple[int, ...], ...]:
        """Every root-to-leaf path in packed slot coordinates."""
        return tuple(self.path_to(leaf) for leaf in self.leaf_slots())

    @property
    def unpacked_chain_rows(self) -> int:
        """Total rows required if every root-to-leaf branch is verified serially."""
        return sum(len(path) for path in self.leaf_paths())

    @property
    def row_reduction_ratio(self) -> float:
        """Factor fewer rows vs serial branch-by-branch verification."""
        if self.packed_rows == 0:
            return 1.0
        return self.unpacked_chain_rows / self.packed_rows

    def is_ancestor(self, ancestor: int, node: int) -> bool:
        """True iff ``ancestor`` lies on the root-to-``node`` path (inclusive)."""
        if not (0 <= ancestor < len(self.tokens) and 0 <= node < len(self.tokens)):
            return False
        return bool((self.ancestor_masks[node] >> ancestor) & 1)

    def expected_tree_tokens(self) -> float:
        """Expected emitted tokens (including bonus) under path-prob independence.

        Every kept draft node adds its own path probability to the expected
        number of accepted tokens when the entire tree is verified in one pass.
        """
        return 1.0 + sum(self.path_probs[1:])

    def expected_best_chain_tokens(self) -> float:
        """Expected emitted tokens if truncated to the single best linear chain."""
        best = 0.0
        for path in self.leaf_paths():
            best = max(best, sum(self.path_probs[s] for s in path[1:]))
        return 1.0 + best


@dataclass(frozen=True)
class PackedTreeBatch:
    """Heterogeneous batch of ``B`` draft trees packed into one flat buffer."""

    tokens: tuple[int, ...]
    parent_indices: tuple[int, ...]
    depths: tuple[int, ...]
    position_ids: tuple[int, ...]
    request_ids: tuple[int, ...]
    slot_offsets: tuple[int, ...]
    local_trees: tuple[PackedDraftTree, ...]

    @property
    def batch_size(self) -> int:
        return len(self.local_trees)

    @property
    def total_rows(self) -> int:
        return len(self.tokens)

    @property
    def unpacked_chain_rows(self) -> int:
        return sum(tree.unpacked_chain_rows for tree in self.local_trees)

    @property
    def row_reduction_ratio(self) -> float:
        if self.total_rows == 0:
            return 1.0
        return self.unpacked_chain_rows / self.total_rows


@dataclass(frozen=True)
class KVCompactionPlan:
    """Exact post-verify gather/scatter map to compact winning tree KV rows."""

    src_slots: tuple[int, ...]
    dst_positions: tuple[int, ...]
    base_pos: int

    @property
    def kept_rows(self) -> int:
        return len(self.src_slots)


@dataclass(frozen=True)
class TreeVerifyVerdict:
    """Result of verifying a packed draft tree against target predictions."""

    accepted_slots: tuple[int, ...]
    accepted_tokens: tuple[int, ...]
    bonus_token: int
    emitted_tokens: tuple[int, ...]
    compaction: KVCompactionPlan

    @property
    def accepted_count(self) -> int:
        return len(self.accepted_tokens)


def pack_draft_tree(
    tree: PrunedTree,
    *,
    root_token: int,
    base_pos: int = 0,
) -> PackedDraftTree:
    """Pack a ``PrunedTree`` into a topologically ordered ``PackedDraftTree``.

    Nodes are ordered by ``(depth, original_index)`` so parents strictly precede
    children (`parent_indices[i] < i`), enabling single-pass bitmask ancestry
    construction and cache-friendly level-order memory layout.
    """
    if base_pos < 0:
        raise ValueError(f"base_pos must be >= 0, got {base_pos}")
    if not tree.nodes:
        raise ValueError("PrunedTree has no root node")
    if tree.nodes[0].parent != -1 or tree.nodes[0].depth != 0:
        raise ValueError("PrunedTree.nodes[0] must be root (parent=-1, depth=0)")

    # Validate tree connectivity and collect topological (depth, orig_idx) order.
    n = len(tree.nodes)
    order = sorted(range(n), key=lambda idx: (tree.nodes[idx].depth, idx))
    orig_to_packed = {orig: packed for packed, orig in enumerate(order)}

    tokens: list[int] = []
    parents: list[int] = []
    depths: list[int] = []
    pos_ids: list[int] = []
    path_probs: list[float] = []
    children_lists: list[list[int]] = [[] for _ in range(n)]
    ancestor_masks: list[int] = [0] * n

    for packed_idx, orig_idx in enumerate(order):
        node = tree.nodes[orig_idx]
        if packed_idx == 0:
            if orig_idx != 0:
                raise ValueError("root node must sort to packed slot 0")
            tok = int(root_token)
            parent_packed = -1
            depth = 0
            mask = 1
        else:
            if not 0 <= node.parent < n:
                raise ValueError(f"node {orig_idx} has out-of-range parent {node.parent}")
            parent_packed = orig_to_packed[node.parent]
            if parent_packed >= packed_idx:
                raise ValueError(f"cycle or invalid depth at node {orig_idx}")
            tok = int(node.token)
            depth = int(node.depth)
            if depth != depths[parent_packed] + 1:
                raise ValueError(
                    f"node {orig_idx} depth {depth} != parent depth + 1 ({depths[parent_packed] + 1})"
                )
            children_lists[parent_packed].append(packed_idx)
            mask = ancestor_masks[parent_packed] | (1 << packed_idx)

        tokens.append(tok)
        parents.append(parent_packed)
        depths.append(depth)
        pos_ids.append(base_pos + depth)
        path_probs.append(float(node.path_prob))
        ancestor_masks[packed_idx] = mask

    return PackedDraftTree(
        tokens=tuple(tokens),
        parent_indices=tuple(parents),
        depths=tuple(depths),
        position_ids=tuple(pos_ids),
        children=tuple(tuple(ch) for ch in children_lists),
        ancestor_masks=tuple(ancestor_masks),
        path_probs=tuple(path_probs),
        base_pos=base_pos,
        original_indices=tuple(order),
    )


def pack_draft_tree_batch(
    requests: Sequence[tuple[PrunedTree, int, int]],
) -> PackedTreeBatch:
    """Pack ``B`` concurrent ``(tree, root_token, base_pos)`` requests into one batch."""
    if not requests:
        raise ValueError("requests must be non-empty")

    local_trees: list[PackedDraftTree] = []
    tokens: list[int] = []
    parents: list[int] = []
    depths: list[int] = []
    pos_ids: list[int] = []
    req_ids: list[int] = []
    offsets: list[int] = [0]

    for req_idx, (tree, root_tok, base_pos) in enumerate(requests):
        packed = pack_draft_tree(tree, root_token=root_tok, base_pos=base_pos)
        base_slot = offsets[-1]
        local_trees.append(packed)
        tokens.extend(packed.tokens)
        parents.extend(-1 if p < 0 else base_slot + p for p in packed.parent_indices)
        depths.extend(packed.depths)
        pos_ids.extend(packed.position_ids)
        req_ids.extend([req_idx] * packed.packed_rows)
        offsets.append(base_slot + packed.packed_rows)

    return PackedTreeBatch(
        tokens=tuple(tokens),
        parent_indices=tuple(parents),
        depths=tuple(depths),
        position_ids=tuple(pos_ids),
        request_ids=tuple(req_ids),
        slot_offsets=tuple(offsets),
        local_trees=tuple(local_trees),
    )


def kv_compaction_plan(
    accepted_slots: Sequence[int],
    *,
    base_pos: int,
) -> KVCompactionPlan:
    """Build exact gather/scatter indices to compact winning tree KV rows."""
    if base_pos < 0:
        raise ValueError(f"base_pos must be >= 0, got {base_pos}")
    slots = tuple(int(s) for s in accepted_slots)
    if not slots or slots[0] != 0:
        raise ValueError("accepted_slots must start at root slot 0")
    dst = tuple(base_pos + depth for depth in range(len(slots)))
    return KVCompactionPlan(src_slots=slots, dst_positions=dst, base_pos=base_pos)


def verify_packed_tree_greedy(
    packed: PackedDraftTree,
    target_argmax: Sequence[int],
) -> TreeVerifyVerdict:
    """Verify an entire packed draft tree greedily in one walk from slot 0.

    At each current slot ``u``, checks ALL sibling children of ``u`` for a
    match against ``target_argmax[u]``. When a match is found, descends into
    that child's verified subtree; otherwise emits ``target_argmax[u]`` as the
    exact bonus token and terminates.
    """
    if len(target_argmax) != packed.packed_rows:
        raise ValueError(
            f"target_argmax length {len(target_argmax)} != packed_rows {packed.packed_rows}"
        )
    cur = 0
    accepted_slots = [0]
    accepted_tokens: list[int] = []
    while True:
        pred = int(target_argmax[cur])
        matched_child = None
        for child in packed.children[cur]:
            if packed.tokens[child] == pred:
                matched_child = child
                break
        if matched_child is None:
            bonus = pred
            break
        accepted_slots.append(matched_child)
        accepted_tokens.append(pred)
        cur = matched_child

    compaction = kv_compaction_plan(accepted_slots, base_pos=packed.base_pos)
    emitted = (*accepted_tokens, bonus)
    return TreeVerifyVerdict(
        accepted_slots=tuple(accepted_slots),
        accepted_tokens=tuple(accepted_tokens),
        bonus_token=bonus,
        emitted_tokens=emitted,
        compaction=compaction,
    )


def _sample_categorical(probs: Mapping[int, float], u: float) -> int:
    total = sum(v for v in probs.values() if v > 0.0)
    if total <= 0.0:
        raise ValueError("target probability distribution has non-positive total mass")
    threshold = u * total
    acc = 0.0
    last_tok = -1
    for tok, p in sorted(probs.items()):
        if p <= 0.0:
            continue
        last_tok = tok
        acc += p
        if threshold < acc:
            return tok
    return last_tok


def verify_packed_tree_stochastic(
    packed: PackedDraftTree,
    target_probs: Sequence[Mapping[int, float]],
    rng: Callable[[], float],
) -> TreeVerifyVerdict:
    """Lossless optimal-coupling tree speculative sampling.

    Because the single masked target forward already evaluated exact target
    probabilities ``p(. | u)`` and verified child subtrees for every child
    ``c in packed.children[u]``, drawing from ``p(. | u)`` and descending into
    the matching child whenever the sampled token is present in the tree is:
      1. 100% lossless (identical marginal distribution to autoregressive
         sampling from the target model at every step), and
      2. Strictly maximal in per-node acceptance probability
         ``sum_{c in children(u)} p(tok(c) | u)``.
    """
    if len(target_probs) != packed.packed_rows:
        raise ValueError(
            f"target_probs length {len(target_probs)} != packed_rows {packed.packed_rows}"
        )
    cur = 0
    accepted_slots = [0]
    accepted_tokens: list[int] = []
    while True:
        dist = target_probs[cur]
        child_by_tok: dict[int, int] = {}
        for child in packed.children[cur]:
            tok = packed.tokens[child]
            if tok in child_by_tok:
                raise ValueError(f"duplicate sibling token {tok} under slot {cur}")
            child_by_tok[tok] = child

        u = float(rng())
        if not (0.0 <= u < 1.0):
            raise ValueError(f"rng() must return a float in [0, 1), got {u}")

        # Partition [0, 1) into accepted child intervals followed by residual.
        total = sum(v for v in dist.values() if v > 0.0)
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError(f"invalid target distribution at slot {cur}")
        threshold = u * total

        acc = 0.0
        matched_child = None
        matched_tok = -1
        for tok, child in sorted(child_by_tok.items()):
            p = float(dist.get(tok, 0.0))
            if p <= 0.0:
                continue
            acc += p
            if threshold < acc:
                matched_child = child
                matched_tok = tok
                break

        if matched_child is not None:
            accepted_slots.append(matched_child)
            accepted_tokens.append(matched_tok)
            cur = matched_child
            continue

        # Rejected all siblings: sample bonus from exact complement p(v | v not in children).
        residual = {
            tok: float(p)
            for tok, p in dist.items()
            if p > 0.0 and tok not in child_by_tok
        }
        if not residual:
            # Numerical boundary when children captured 100% of mass and u ~ 1.0.
            last_tok = max(child_by_tok)
            accepted_slots.append(child_by_tok[last_tok])
            accepted_tokens.append(last_tok)
            cur = child_by_tok[last_tok]
            continue

        rem_mass = total - acc
        u_res = min(max((threshold - acc) / rem_mass, 0.0), math.nextafter(1.0, 0.0))
        bonus = _sample_categorical(residual, u_res)
        break

    compaction = kv_compaction_plan(accepted_slots, base_pos=packed.base_pos)
    emitted = (*accepted_tokens, bonus)
    return TreeVerifyVerdict(
        accepted_slots=tuple(accepted_slots),
        accepted_tokens=tuple(accepted_tokens),
        bonus_token=bonus,
        emitted_tokens=emitted,
        compaction=compaction,
    )


# ---------------------------------------------------------------------------
# Vectorized tree masks, KV compaction, and single-pass masked tree attention
# ---------------------------------------------------------------------------


def build_tree_attention_mask(
    packed: PackedDraftTree,
    *,
    additive: bool = False,
):
    """Build ``[N, N]`` causal tree attention mask from packed ancestor bitmasks.

    When ``additive=False``, returns a boolean mask (True = attend).
    When ``additive=True``, returns a float32 mask (0.0 = attend, -inf = block).
    """
    import numpy as np

    n = packed.packed_rows
    if packed.fits_uint64_mask:
        masks = np.asarray(packed.ancestor_masks, dtype=np.uint64)[:, None]
        bits = np.uint64(1) << np.arange(n, dtype=np.uint64)[None, :]
        allow = (masks & bits) != 0
    else:
        # Column j is bit j, with the final byte padded to a whole byte.
        width = (n + 7) // 8
        encoded = b"".join(mask.to_bytes(width, "little") for mask in packed.ancestor_masks)
        rows = np.frombuffer(encoded, dtype=np.uint8).reshape(n, width)
        allow = np.unpackbits(rows, axis=1, count=n, bitorder="little").view(np.bool_)
    if not additive:
        return allow
    out = np.full((n, n), -np.inf, dtype=np.float32)
    out[allow] = 0.0
    return out


def build_batch_attention_mask(
    batch: PackedTreeBatch,
    *,
    additive: bool = False,
):
    """Build ``[N_total, N_total]`` block-diagonal causal tree mask for a batch."""
    import numpy as np

    total = batch.total_rows
    allow = np.zeros((total, total), dtype=np.bool_)
    for req_idx, tree in enumerate(batch.local_trees):
        start = batch.slot_offsets[req_idx]
        end = batch.slot_offsets[req_idx + 1]
        allow[start:end, start:end] = build_tree_attention_mask(tree, additive=False)
    if not additive:
        return allow
    out = np.full((total, total), -np.inf, dtype=np.float32)
    out[allow] = 0.0
    return out


def compact_tree_kv(
    kv_prefix,
    kv_tree,
    plan: KVCompactionPlan,
):
    """Compact prefix KV ``[H, S, D]`` + accepted tree KV ``[H, N, D]`` in one gather.

    Drops all rejected sibling branches and returns a contiguous ``[H, S + M, D]``
    KV tensor matching serial autoregressive decode bit-for-bit.
    """
    import numpy as np

    src = np.asarray(plan.src_slots, dtype=np.int64)
    kept = kv_tree[:, src, :]
    if kv_prefix.shape[1] == 0:
        return np.ascontiguousarray(kept)
    return np.ascontiguousarray(np.concatenate([kv_prefix, kept], axis=1))


def serial_chain_attention(
    q_tree,
    k_tree,
    v_tree,
    k_prefix,
    v_prefix,
    packed: PackedDraftTree,
    *,
    read_counter: dict[str, int] | None = None,
):
    """Baseline: verify every root-to-leaf chain independently (re-reads prefix per leaf).

    Returns ``[H, N, D]`` float32 attention output for every packed node by
    running standard causal attention on each root-to-leaf chain separately.
    """
    import numpy as np

    q = np.ascontiguousarray(q_tree, dtype=np.float32)
    k = np.ascontiguousarray(k_tree, dtype=np.float32)
    v = np.ascontiguousarray(v_tree, dtype=np.float32)
    kp = np.ascontiguousarray(k_prefix, dtype=np.float32)
    vp = np.ascontiguousarray(v_prefix, dtype=np.float32)

    h, n, d = q.shape
    s_pre = kp.shape[1]
    scale = np.float32(1.0 / math.sqrt(d))
    out = np.zeros((h, n, d), dtype=np.float32)
    filled = [False] * n

    for path in packed.leaf_paths():
        idx = np.asarray(path, dtype=np.int64)
        length = len(path)
        if read_counter is not None:
            read_counter["prefix_kv_reads"] = read_counter.get("prefix_kv_reads", 0) + 1
            read_counter["query_rows"] = read_counter.get("query_rows", 0) + length

        qp = q[:, idx, :]
        k_full = np.concatenate([kp, k[:, idx, :]], axis=1) if s_pre > 0 else k[:, idx, :]
        v_full = np.concatenate([vp, v[:, idx, :]], axis=1) if s_pre > 0 else v[:, idx, :]

        scores = np.matmul(qp, np.swapaxes(k_full, -1, -2)) * scale
        if length > 1:
            tri_block = np.triu(np.ones((length, length), dtype=np.bool_), k=1)
            scores[:, :, s_pre:][:, tri_block] = -np.inf
        scores -= scores.max(axis=-1, keepdims=True)
        weights = np.exp(scores)
        weights /= weights.sum(axis=-1, keepdims=True)
        path_out = np.matmul(weights, v_full)

        for pos, slot in enumerate(path):
            if not filled[slot]:
                out[:, slot, :] = path_out[:, pos, :]
                filled[slot] = True
    return out


def _split_masked_attention(q, k, v, kp, vp, allow_mask, scale):
    """Fused in-place split prefix+tree attention avoiding concat, strided copies, and exp(-inf)."""
    import numpy as np

    s_pre = kp.shape[1]
    blocked = ~allow_mask

    s_tree = np.matmul(q, np.swapaxes(k, -1, -2))
    s_tree *= scale
    s_tree[:, blocked] = np.float32(-np.inf)
    m_tree = s_tree.max(axis=-1, keepdims=True)

    if s_pre > 0:
        s_prefix = np.matmul(q, np.swapaxes(kp, -1, -2))
        s_prefix *= scale
        m = np.maximum(s_prefix.max(axis=-1, keepdims=True), m_tree)
        s_prefix -= m
        np.exp(s_prefix, out=s_prefix)

        s_tree -= m
        s_tree[:, blocked] = np.float32(0.0)
        np.exp(s_tree, out=s_tree)
        s_tree[:, blocked] = np.float32(0.0)

        denom = s_prefix.sum(axis=-1, keepdims=True) + s_tree.sum(axis=-1, keepdims=True)
        out = np.matmul(s_prefix, vp)
        out += np.matmul(s_tree, v)
        out /= denom
        return out

    s_tree -= m_tree
    s_tree[:, blocked] = np.float32(0.0)
    np.exp(s_tree, out=s_tree)
    s_tree[:, blocked] = np.float32(0.0)
    out = np.matmul(s_tree, v)
    out /= s_tree.sum(axis=-1, keepdims=True)
    return out


def packed_tree_attention(
    q_tree,
    k_tree,
    v_tree,
    k_prefix,
    v_prefix,
    packed: PackedDraftTree,
    *,
    tree_mask=None,
    read_counter: dict[str, int] | None = None,
):
    """Single-forward masked tree attention: reads prefix KV ONCE for the whole tree.

    Computes attention for all ``N = packed.packed_rows`` nodes simultaneously
    using the exact causal tree mask derived from ``packed.ancestor_masks``,
    splitting prefix and tree softmax so prefix KV is never copied or
    concatenated and masked slots never hit libm ``exp(-inf)`` slow paths.
    """
    import numpy as np

    q = np.ascontiguousarray(q_tree, dtype=np.float32)
    k = np.ascontiguousarray(k_tree, dtype=np.float32)
    v = np.ascontiguousarray(v_tree, dtype=np.float32)
    kp = np.ascontiguousarray(k_prefix, dtype=np.float32)
    vp = np.ascontiguousarray(v_prefix, dtype=np.float32)

    _, n, d = q.shape
    scale = np.float32(1.0 / math.sqrt(d))
    allow = build_tree_attention_mask(packed, additive=False) if tree_mask is None else tree_mask

    if read_counter is not None:
        read_counter["prefix_kv_reads"] = read_counter.get("prefix_kv_reads", 0) + 1
        read_counter["query_rows"] = read_counter.get("query_rows", 0) + n

    return _split_masked_attention(q, k, v, kp, vp, allow, scale)


def bit_exact_tree_attention(
    q_tree,
    k_tree,
    v_tree,
    k_prefix,
    v_prefix,
    packed: PackedDraftTree,
):
    """Bitwise-exact (0-ULP) reference tree attention matching per-chain order.

    Evaluates each node strictly against ``[prefix | ancestors(node)]`` using
    identical vector reduction order to a single-node causal decode step.
    """
    import numpy as np

    q = np.ascontiguousarray(q_tree, dtype=np.float32)
    k = np.ascontiguousarray(k_tree, dtype=np.float32)
    v = np.ascontiguousarray(v_tree, dtype=np.float32)
    kp = np.ascontiguousarray(k_prefix, dtype=np.float32)
    vp = np.ascontiguousarray(v_prefix, dtype=np.float32)

    h, n, d = q.shape
    s_pre = kp.shape[1]
    scale = np.float32(1.0 / math.sqrt(d))
    out = np.empty((h, n, d), dtype=np.float32)

    for slot in range(n):
        anc = np.asarray(packed.path_to(slot), dtype=np.int64)
        k_full = np.concatenate([kp, k[:, anc, :]], axis=1) if s_pre > 0 else k[:, anc, :]
        v_full = np.concatenate([vp, v[:, anc, :]], axis=1) if s_pre > 0 else v[:, anc, :]
        qs = q[:, slot : slot + 1, :]
        scores = np.matmul(qs, np.swapaxes(k_full, -1, -2)) * scale
        scores -= scores.max(axis=-1, keepdims=True)
        w = np.exp(scores)
        w /= w.sum(axis=-1, keepdims=True)
        out[:, slot, :] = np.matmul(w, v_full)[:, 0, :]
    return out


def packed_batch_tree_attention(
    q_batch,
    k_batch,
    v_batch,
    k_shared_prefix,
    v_shared_prefix,
    batch: PackedTreeBatch,
    *,
    batch_mask=None,
    read_counter: dict[str, int] | None = None,
):
    """Single-forward attention over ``B`` packed trees sharing one prefix KV cache.

    Reads ``k_shared_prefix`` and ``v_shared_prefix`` ONCE across all ``B``
    requests and all of their branches while enforcing the block-diagonal
    causal tree mask (zero cross-request or sibling leakage).
    """
    import numpy as np

    q = np.ascontiguousarray(q_batch, dtype=np.float32)
    k = np.ascontiguousarray(k_batch, dtype=np.float32)
    v = np.ascontiguousarray(v_batch, dtype=np.float32)
    kp = np.ascontiguousarray(k_shared_prefix, dtype=np.float32)
    vp = np.ascontiguousarray(v_shared_prefix, dtype=np.float32)

    _, total, d = q.shape
    if total != batch.total_rows:
        raise ValueError(f"q_batch has {total} rows, expected {batch.total_rows}")
    scale = np.float32(1.0 / math.sqrt(d))
    allow = build_batch_attention_mask(batch, additive=False) if batch_mask is None else batch_mask

    if read_counter is not None:
        read_counter["prefix_kv_reads"] = read_counter.get("prefix_kv_reads", 0) + 1
        read_counter["query_rows"] = read_counter.get("query_rows", 0) + total

    return _split_masked_attention(q, k, v, kp, vp, allow, scale)


def packed_tree_attention_mlx(
    q_tree: Any,
    k_tree: Any,
    v_tree: Any,
    k_prefix: Any,
    v_prefix: Any,
    packed: PackedDraftTree,
):
    """Metal/Vulkan MLX single-pass masked tree attention using ``mx.fast.scaled_dot_product_attention``."""
    import mlx.core as mx

    n = packed.packed_rows
    s_pre = int(k_prefix.shape[2])
    d = int(q_tree.shape[-1])
    scale = 1.0 / math.sqrt(d)

    tree_mask = mx.array(build_tree_attention_mask(packed, additive=True))
    if s_pre > 0:
        prefix_zeros = mx.zeros((n, s_pre), dtype=mx.float32)
        full_mask = mx.concatenate([prefix_zeros, tree_mask], axis=-1)
        k_full = mx.concatenate([k_prefix, k_tree], axis=2)
        v_full = mx.concatenate([v_prefix, v_tree], axis=2)
    else:
        full_mask = tree_mask
        k_full = k_tree
        v_full = v_tree

    return mx.fast.scaled_dot_product_attention(
        q_tree,
        k_full,
        v_full,
        scale=scale,
        mask=full_mask[None, None, :, :].astype(q_tree.dtype),
    )
