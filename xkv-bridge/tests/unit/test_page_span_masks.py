"""Canonical page partitions, physical read order, and live gather parity."""

from itertools import groupby
from random import Random
from unittest.mock import patch

import numpy as np
import pytest

from xkv import shared_page
from xkv.paged_batch import PagedBatch
from xkv.tensor import BF16, F16

BS = 16


def _reference(tables, block_size, lengths):
    """Independent partition per column, then merge adjacent equal partitions."""
    columns = []
    for c in range(max(((n + block_size - 1) // block_size for n in lengths), default=0)):
        groups = {}
        for q, (table, n) in enumerate(zip(tables, lengths, strict=True)):
            if c * block_size < n:
                groups.setdefault(table[c], []).append(q)
        columns.append(tuple((tuple(ids), block) for block, ids in groups.items()))
    result = []
    c0 = 0
    for signature, run in groupby(columns, lambda col: tuple(ids for ids, _ in col)):
        cols = list(run)
        c1 = c0 + len(cols)
        result.append(shared_page.Span(c0, c1, tuple(
            shared_page.Group(frozenset(ids), tuple(col[i][1] for col in cols))
            for i, ids in enumerate(signature)
        )))
        c0 = c1
    return result


@pytest.mark.parametrize("width", [0, 1, 4, 8, 73])
def test_partition_and_fetch_order_equal_reference_across_ragged_tables(width):
    rng = Random(926 + width)
    for trial in range(30):
        n_cols = 1 + trial
        # Sparse/large physical IDs, overlap in different columns, stable
        # runs interrupted by splits and rejoins, and inactive readers.
        tables = [[2**39 + rng.randrange(1 + width // 3) for _ in range(n_cols)] for _ in range(width)]
        lengths = [rng.randrange(n_cols * BS + 1) for _ in range(width)]
        expected = _reference(tables, BS, lengths)
        plan = shared_page.plan_spans(tables, BS, lengths)
        assert plan == expected
        assert shared_page.schedule(plan) == shared_page.schedule(expected)


def test_reordered_physical_ids_keep_the_first_reader_order_and_merge_runs():
    tables = [[8002, 1003, 4], [3, 940, 4], [8002, 1003, 5], [3, 940, 4]]
    plan = shared_page.plan_spans(tables, BS, [3 * BS] * 4)
    assert plan == [
        shared_page.Span(0, 2, (
            shared_page.Group(frozenset({0, 2}), (8002, 1003)),
            shared_page.Group(frozenset({1, 3}), (3, 940)),
        )),
        shared_page.Span(2, 3, (
            shared_page.Group(frozenset({0, 1, 3}), (4,)),
            shared_page.Group(frozenset({2}), (5,)),
        )),
    ]


@pytest.mark.parametrize("encoding", [F16, BF16])
def test_live_page_crossings_keep_every_kv_bit_and_physical_fetch(encoding):
    rng = np.random.default_rng(44)
    memory = rng.integers(0, 65536, (24, 2, BS, 128), dtype=np.uint16)
    buffer = memory.view(np.float16) if encoding == F16 else memory
    tables = [[7, 1, 10, 11], [7, 1, 14, 17], [7, 1, 10, 20], [7, 15, 14, 17]]
    lengths = [2 * BS, 2 * BS - 1, BS, 2 * BS]
    a, b = PagedBatch(buffer, encoding), PagedBatch(buffer, encoding)
    for table, n in zip(tables, lengths, strict=True):
        assert a.open(table, n) == b.open(table, n)

    for deltas in ((0, 0, 0, 0), (1, 1, 1, 0), (BS, 4, 2 * BS, BS)):
        for i, dt in enumerate(deltas):
            a.append(i, dt)
            b.append(i, dt)
        with patch.object(shared_page, "plan_spans", _reference):
            before = a.gather()
        after = b.gather()
        assert tuple(before) == tuple(after)
        assert a.fetches == b.fetches
        for key in before:
            for want, got in zip(before[key], after[key], strict=True):
                assert (got.shape, got.encoding, got.dim_order) == (want.shape, want.encoding, want.dim_order)
                np.testing.assert_array_equal(got.data["x"].view(np.uint16), want.data["x"].view(np.uint16))
