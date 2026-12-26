"""Bit parity and lifetime of metadata-only multi-slot page runs."""

from collections import Counter

import numpy as np
import pytest

from xkv import shared_page
from xkv.engines import shared_paged, vllm_paged
from xkv.paged_batch import PagedBatch
from xkv.tensor import BF16, F8E4M3, F16, F32

H, BS, D = 3, 16, 32


def _assert_pair(actual, reference):
    for got, want in zip(actual, reference, strict=True):
        assert (got.encoding, got.dim_order, got.hadamard, got.shape) == (
            want.encoding, want.dim_order, want.hadamard, want.shape)
        assert got.data["x"].flags.c_contiguous
        # Compare bytes, not floats: NaN payloads and signed zero are data.
        assert got.data["x"].tobytes() == want.data["x"].tobytes()
        if got.encoding == F8E4M3:
            assert got.data["scale"].tobytes() == want.data["scale"].tobytes()


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("encoding,dtype,word", [
    (F16, np.float16, np.uint16), (BF16, np.uint16, np.uint16),
    (F32, np.float32, np.uint32), (F8E4M3, np.uint8, np.uint8),
])
def test_mixed_runs_are_bit_exact_on_both_layouts(layout, encoding, dtype, word):
    rng = np.random.default_rng(6)
    shape = (32, H, BS, 2 * D) if layout == "HND" else (32, BS, H, 2 * D)
    kv = rng.integers(0, np.iinfo(word).max, size=shape, endpoint=True, dtype=word).view(dtype)
    if layout == "NHD":
        kv = kv.transpose(0, 2, 1, 3)
    tables = [[2, 3, 4, 4, 5, 13, 14], [2, 3, 4, 4, 5, 17, 18],
              [2, 3, 4, 4, 5, 20, 11], []]
    lengths = [6 * BS + 3, 5 * BS + 1, 6 * BS + 8, 0]
    pool = PagedBatch(kv, encoding)
    for table, n in zip(tables, lengths, strict=True):
        pool.open(table, n)
    ks, vs = np.array([1, 2, 3], np.float32), np.array([4, 5, 6], np.float32)
    got = pool.gather(ks, vs)
    for seq, pair in got.items():
        _assert_pair(pair, vllm_paged.gather(kv, tables[seq], lengths[seq], encoding, ks, vs))
        for t in pair:
            assert not np.shares_memory(t.data["x"], kv)
    assert not np.shares_memory(got[0][0].data["x"], got[1][0].data["x"])
    expected = Counter(block for span in shared_page.plan_spans(tables, BS, lengths)
                       for group in span.groups for block in group.blocks)
    assert pool.fetches == expected and expected[4] == 2


def test_metadata_reuses_inside_page_and_replans_on_slot_changes(monkeypatch):
    kv = np.arange(8 * H * BS * 2 * D, dtype=np.float32).reshape(8, H, BS, 2 * D)
    pool = PagedBatch(kv, F32)
    tables = [[0, 1, 2], [0, 1, 3]]
    lengths = [BS + 1, BS + 2]
    a, b = [pool.open(t, n) for t, n in zip(tables, lengths, strict=True)]
    original = shared_paged._plan_batch
    plans = []

    def count_plans(tables, bs, lengths):
        plans.append(tuple(lengths))
        return original(tables, bs, lengths)

    monkeypatch.setattr(shared_paged, "_plan_batch", count_plans)
    before = pool.gather()
    pool.append(a, 2)
    lengths[0] += 2
    kv[1, :, 1:3, :] = -123.5
    inside_page = pool.gather()
    assert len(plans) == 1
    _assert_pair(inside_page[a], vllm_paged.gather(kv, tables[0], lengths[0], F32))
    assert before[b][0].data["x"][0, BS + 1, 0] != -123.5  # prior snapshot stays owned

    pool.append(a, BS)  # now activates the third page
    lengths[0] += BS
    _assert_pair(pool.gather()[a], vllm_paged.gather(kv, tables[0], lengths[0], F32))
    assert len(plans) == 2

    pool.close(b)
    assert set(pool.gather()) == {a}  # disjoint/private fallback after membership change
    c = pool.open([4, 5, 6], lengths[1])  # same page count, different physical IDs
    reopened = pool.gather()
    assert set(reopened) == {a, c}
    _assert_pair(reopened[c], vllm_paged.gather(kv, [4, 5, 6], lengths[1], F32))
    assert len(plans) == 4


def test_compacted_range_is_a_view_and_custom_reader_keeps_fetch_order():
    kv = np.arange(6 * H * BS * 2 * D, dtype=np.float32).reshape(6, H, BS, 2 * D)
    tables, lengths = [[0, 1, 2], [0, 1, 3]], [2 * BS + 1, 3 * BS]
    spans = shared_page.plan_spans(tables, BS, lengths)
    assert [(r.column, r.block, r.count) for r in shared_paged._compact(spans)] == [
        (0, 0, 2), (2, 2, 1), (2, 3, 1)]
    view = shared_paged.SharedReader(kv)._fetch_run(0, 2)
    assert np.shares_memory(view, kv)

    class StagingReader(shared_paged.SharedReader):
        def __init__(self):
            super().__init__(kv)
            self.tile = np.empty_like(kv[0])
            self.order = []

        def fetch(self, block):
            self.order.append(block)
            np.copyto(self.tile, super().fetch(block))
            return self.tile

    reader = StagingReader()
    got = shared_paged.shared_gather(kv, spans, tables, lengths, F32, reader=reader)
    assert reader.order == [0, 1, 2, 3]
    for q, pair in enumerate(got):
        _assert_pair(pair, vllm_paged.gather(kv, tables[q], lengths[q], F32))
