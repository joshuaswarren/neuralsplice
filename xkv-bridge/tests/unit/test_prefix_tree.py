"""Prefix-tree block index: sharing is exact, private until committed, refcounted on release."""

import threading

import numpy as np
import pytest

from xkv import prefix_tree
from xkv.engines import vllm_paged
from xkv.tensor import F16, encode

BS = 4
H, D = 2, 8


def kv_for(ids):
    """Deterministic K and V, [H, S, D], that depend only on the token id and its position."""
    ids = np.asarray(ids, dtype=np.float64)
    pos = np.arange(len(ids), dtype=np.float64)
    base = ids[:, None] * 0.5 + pos[:, None] * 0.25 + np.arange(D)[None, :] * 0.125
    k = np.stack([base, base + 1.0]).astype(np.float32)
    v = np.stack([base - 0.5, base + 2.0]).astype(np.float32)
    return k, v


def publish(tree, seq):
    seq.write_plan()
    tree.commit(seq)


def test_identical_prompts_share_every_block():
    tree = prefix_tree.PrefixTree(block_size=BS)
    a = tree.allocate(range(12))
    publish(tree, a)
    b = tree.allocate(range(12))
    publish(tree, b)
    assert a.block_table == b.block_table
    assert tree.allocated_blocks == 3  # one copy of the prompt, not two
    assert tree.hits == 3
    assert b.write_plan() == []  # nothing left for the second request to write
    assert b.shared_blocks == 3


def test_divergence_inside_a_block_shares_nothing_from_that_block():
    tree = prefix_tree.PrefixTree(block_size=BS)
    a = tree.allocate([1, 2, 3, 4, 5, 6, 7, 8])
    publish(tree, a)
    b = tree.allocate([1, 2, 3, 4, 5, 6, 7, 9])  # differs in the last token of block 1
    publish(tree, b)
    assert b.block_table[:1] == a.block_table[:1]
    assert b.block_table[1] != a.block_table[1]
    assert tree.allocated_blocks == 3


def test_tail_block_is_private_until_it_fills():
    tree = prefix_tree.PrefixTree(block_size=BS)
    a = tree.allocate([1, 2, 3, 4, 5, 6])
    publish(tree, a)
    assert a.tail_block is not None
    b = tree.allocate([1, 2, 3, 4, 5, 6])
    publish(tree, b)
    assert b.tail_block != a.tail_block  # a half-filled block is never advertised
    assert b.block_table[:1] == a.block_table[:1]
    assert tree.allocated_blocks == 3

    tree.append(a, [7, 8])  # fills a's tail; now the same continuation can be shared
    publish(tree, a)
    assert a.tail_block is None
    c = tree.allocate([1, 2, 3, 4, 5, 6, 7, 8])
    assert c.write_plan() == []
    assert c.block_table == a.block_table


def test_uncommitted_blocks_are_not_matched():
    tree = prefix_tree.PrefixTree(block_size=BS)
    a = tree.allocate(range(8))  # written but not yet committed
    b = tree.allocate(range(8))
    assert a.block_table != b.block_table
    assert tree.hits == 0
    publish(tree, a)
    publish(tree, b)
    assert a.block_table == b.block_table  # the late publisher adopts the indexed blocks
    assert tree.stats()["blocks_in_use"] == 2
    assert tree.stats()["free_blocks"] == 2


def test_commit_adopts_a_block_another_request_published_first():
    tree = prefix_tree.PrefixTree(block_size=BS)
    a, b = tree.allocate(range(8)), tree.allocate(range(8))
    publish(tree, a)
    publish(tree, b)
    assert b.block_table == a.block_table
    assert [n.refs for n in b._nodes] == [2, 2]
    tree.release(b)
    tree.release(a)
    stats = tree.stats()
    assert stats["blocks_in_use"] == 0 and stats["indexed_blocks"] == 0
    assert stats["free_blocks"] == 4  # both duplicates came back too


def test_release_keeps_shared_blocks_and_returns_the_rest():
    tree = prefix_tree.PrefixTree(block_size=BS)
    a = tree.allocate([1, 2, 3, 4, 5, 6, 7, 8])
    publish(tree, a)
    b = tree.allocate([1, 2, 3, 4, 9, 9, 9, 9])
    publish(tree, b)
    assert tree.stats()["blocks_in_use"] == 3
    tree.release(a)
    stats = tree.stats()
    assert stats["blocks_in_use"] == 2 and stats["indexed_blocks"] == 2
    tree.release(b)
    stats = tree.stats()
    assert stats["blocks_in_use"] == 0 and stats["free_blocks"] == 3 and stats["indexed_blocks"] == 0


def test_release_returns_the_private_tail():
    tree = prefix_tree.PrefixTree(block_size=BS)
    a = tree.allocate([1, 2, 3])
    publish(tree, a)
    assert tree.stats()["blocks_in_use"] == 1
    tree.release(a)
    assert tree.stats()["blocks_in_use"] == 0


def test_pool_capacity_and_freelist_reuse():
    tree = prefix_tree.PrefixTree(block_size=BS, num_blocks=2)
    a = tree.allocate(range(8))
    publish(tree, a)
    with pytest.raises(prefix_tree.BlockPoolExhausted):
        tree.allocate(range(8, 16))
    tree.release(a)
    b = tree.allocate(range(8, 16))  # served from the free list, no fresh id
    assert tree.stats()["fresh_blocks"] == 2
    assert tree.stats()["reused_from_freelist"] == 2
    assert tree.allocated_blocks == 4
    assert max(b.block_table) < 2


def test_keys_namespace_the_index():
    one = prefix_tree.PrefixTree(block_size=BS, key=b"model-a")
    two = prefix_tree.PrefixTree(block_size=BS, key=b"model-b")
    a, b = one.allocate(range(8)), two.allocate(range(8))
    assert a.block_table == b.block_table == [0, 1]  # same ids, different pools
    assert one.hits == two.hits == 0


def test_write_plan_names_only_the_blocks_this_request_owns():
    tree = prefix_tree.PrefixTree(block_size=BS)
    a = tree.allocate(range(10))
    assert a.write_plan() == [(0, a.block_table[0], 0, 4), (1, a.block_table[1], 4, 8),
                              (2, a.block_table[2], 8, 10)]
    publish(tree, a)
    b = tree.allocate([0, 1, 2, 3, 4, 5, 6, 7, 99, 100])
    assert b.write_plan() == [(2, b.block_table[2], 8, 10)]


def test_append_grows_through_the_tail_then_takes_blocks():
    tree = prefix_tree.PrefixTree(block_size=BS)
    a = tree.allocate([1, 2, 3])
    publish(tree, a)
    tree.append(a, [4, 5, 6, 7, 8])  # fills the tail and opens one more
    assert a.n_tokens == 8
    assert a.tail_block is None
    assert len(a.block_table) == 2
    tree.append(a, [9])
    assert a.tail_block is not None and len(a.block_table) == 3
    publish(tree, a)
    b = tree.allocate([1, 2, 3, 4, 5, 6, 7, 8, 9])
    assert b.write_plan() == [(2, b.block_table[2], 8, 9)]  # only its own tail
    assert b.block_table[:2] == a.block_table[:2]  # the decode-grown prefix is indexed


def test_append_exhaustion_leaves_private_tail_unchanged():
    tree = prefix_tree.PrefixTree(block_size=BS, num_blocks=1)
    seq = tree.allocate([1, 2, 3])
    tail = seq.tail_block
    before = tree.stats()

    with pytest.raises(prefix_tree.BlockPoolExhausted):
        tree.append(seq, [4, 5])  # 4 fits the tail, but 5 needs another block

    assert seq.n_tokens == 3
    assert seq.block_table == [tail]
    assert seq._nodes == []
    assert seq.tail_block == tail
    assert seq._tail_tokens == [1, 2, 3]
    assert seq.write_plan() == [(0, tail, 0, 3)]
    assert tree.stats() == before

    # An exact fill can still reuse the tail and publish the intended prefix.
    tree.append(seq, [4])
    publish(tree, seq)
    assert tree.allocate([1, 2, 3, 4]).write_plan() == []


def test_dead_sequences_are_refused():
    tree = prefix_tree.PrefixTree(block_size=BS)
    a = tree.allocate(range(8))
    tree.release(a)
    for call in (lambda: tree.commit(a), lambda: tree.append(a, [1]), lambda: tree.release(a)):
        with pytest.raises(KeyError):
            call()


def test_refusals():
    with pytest.raises(ValueError, match="block_size"):
        prefix_tree.PrefixTree(block_size=0)
    with pytest.raises(ValueError, match="num_blocks"):
        prefix_tree.PrefixTree(num_blocks=-1)
    tree = prefix_tree.PrefixTree(block_size=BS)
    with pytest.raises(ValueError, match="one-dimensional"):
        tree.allocate(np.zeros((2, 2), dtype=np.uint32))
    with pytest.raises(ValueError, match="integers"):
        tree.allocate([1.5, 2.5])
    with pytest.raises(ValueError, match=r"\[0, 2\*\*32\)"):
        tree.allocate([-1])


def agent_prompts(agents=4, system=64, turns=3, turn=16, seed=7):
    rng = np.random.default_rng(seed)
    sys_ids = rng.integers(1, 32000, size=system, dtype=np.uint32)
    prompts = []
    for _ in range(agents):
        parts = [sys_ids]
        for _ in range(turns):
            parts.append(rng.integers(1, 32000, size=turn, dtype=np.uint32))
        prompts.append(np.concatenate(parts))
    return prompts


def test_four_agents_reach_the_block_floor():
    prompts = agent_prompts()
    tree = prefix_tree.PrefixTree(block_size=BS)
    seqs = []
    for prompt in prompts:
        seq = tree.allocate(prompt)
        publish(tree, seq)
        seqs.append(seq)
    private = sum(prefix_tree.blocks_for(len(p), BS) for p in prompts)
    assert tree.allocated_blocks == prefix_tree.unique_blocks(prompts, BS)
    assert tree.allocated_blocks < private
    system_blocks = 64 // BS
    assert all(seq.shared_blocks == system_blocks for seq in seqs)


def test_shared_blocks_serve_the_same_rows_as_a_private_pool():
    prompts = agent_prompts(system=32, turns=2, turn=12)
    tree = prefix_tree.PrefixTree(block_size=BS)
    private_blocks = sum(prefix_tree.blocks_for(len(p), BS) for p in prompts)
    dedup = np.zeros((private_blocks, H, BS, 2 * D), np.float16)  # an arena; the tree uses part of it
    private = np.zeros((private_blocks, H, BS, 2 * D), np.float16)
    seqs = []
    for prompt in prompts:
        seq = tree.allocate(prompt)
        k, v = kv_for(prompt)
        for _, block, start, stop in seq.write_plan():  # only the blocks this request owns
            vllm_paged.scatter(encode(k[:, start:stop], F16), encode(v[:, start:stop], F16), dedup, [block])
        publish(tree, seq)
        seqs.append(seq)
    cursor = 0
    for prompt, seq in zip(prompts, seqs, strict=True):
        k, v = kv_for(prompt)
        table = list(range(cursor, cursor + prefix_tree.blocks_for(len(prompt), BS)))
        cursor += len(table)
        vllm_paged.scatter(encode(k, F16), encode(v, F16), private, table)
        got = vllm_paged.gather(dedup, seq.block_table, seq.n_tokens, F16)
        want = vllm_paged.gather(private, table, len(prompt), F16)
        for a, b in zip(got, want, strict=True):
            assert np.array_equal(a.data["x"], b.data["x"])
    assert tree.peak_blocks < private_blocks


def test_concurrent_agents_share_the_prefix():
    prompts = agent_prompts()
    tree = prefix_tree.PrefixTree(block_size=BS)
    seqs: list[prefix_tree.PrefixSequence] = []
    errors: list[BaseException] = []
    guard = threading.Lock()

    def serve(prompt):
        try:
            seq = tree.allocate(prompt)
            tree.append(seq, np.arange(BS, dtype=np.uint32))  # one whole block, no tail
            publish(tree, seq)
            with guard:
                seqs.append(seq)
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=serve, args=(p,)) for p in prompts]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    stats = tree.stats()
    assert stats["live_sequences"] == len(prompts)
    # Whatever the interleaving, the index ends with one node per distinct prefix
    # and every agent names the same physical blocks for the shared system prompt.
    grown = [np.concatenate([p, np.arange(BS, dtype=np.uint32)]) for p in prompts]
    assert stats["indexed_blocks"] == prefix_tree.unique_blocks(grown, BS)
    assert len({tuple(seq.block_table[:16]) for seq in seqs}) == 1


def test_commit_refuses_rows_no_write_plan_has_named():
    tree = prefix_tree.PrefixTree(block_size=BS)
    seq = tree.allocate(range(6))
    seq.write_plan()
    tree.append(seq, [6, 7])  # fills the tail after the plan was taken
    with pytest.raises(ValueError, match="write_plan"):
        tree.commit(seq)
    assert tree.stats()["indexed_blocks"] == 0, "a refused commit publishes nothing"
    assert tree.allocate(range(8)).shared_blocks == 0
    seq.write_plan()
    tree.commit(seq)
    assert tree.allocate(range(8)).block_table == seq.block_table
