import json

import numpy as np
import pytest

from xkv import rope, shared_page
from xkv.engines import shared_paged, vllm_paged
from xkv.tensor import BF16, F8E4M3, F16, EncodedTensor

H, D, BS = 2, 64, 16


def layer(n_blocks, dtype=np.float16, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_blocks, H, BS, 2 * D)).astype(dtype)


def encoded_layer(n_blocks, encoding, seed=0):
    """A paged layer holding valid values in `encoding`'s storage type."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_blocks, H, BS, 2 * D)).astype(np.float32)
    if encoding == BF16:
        return (x.view(np.uint32) >> 16).astype(np.uint16)
    if encoding == F8E4M3:
        torch = pytest.importorskip("torch")
        return torch.from_numpy(x).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    return x.astype(np.float16)


def tables_with_tail(n_shared, tails, start=0):
    """`width` tables sharing n_shared physical blocks, then private tail blocks.

    tails: per-query tail block counts. Returns (tables, lengths) where every
    query reads all shared columns plus its whole tail.
    """
    shared = list(range(start, start + n_shared))
    nxt = start + n_shared
    tables, lengths = [], []
    for n_tail in tails:
        tables.append(shared + list(range(nxt, nxt + n_tail)))
        lengths.append((n_shared + n_tail) * BS)
        nxt += n_tail
    return tables, lengths


def test_full_share_is_one_width4_span():
    tables = [[5, 6, 7]] * 4
    spans = shared_page.plan_spans(tables, BS, [48] * 4)
    assert len(spans) == 1
    span = spans[0]
    assert (span.c0, span.c1, span.width) == (0, 3, 4)
    assert len(span.groups) == 1
    assert span.groups[0].readers == frozenset({0, 1, 2, 3})
    assert span.groups[0].blocks == (5, 6, 7)


def test_divergence_splits_the_span_not_the_promise():
    # q3's table diverges at column 2: the certified width drops there,
    # the first two columns stay width-4, and nobody is trusted back in.
    tables = [[5, 6, 7, 8], [5, 6, 7, 8], [5, 6, 7, 8], [5, 6, 40, 41]]
    spans = shared_page.plan_spans(tables, BS, [64] * 4)
    assert [(s.c0, s.c1, s.width) for s in spans] == [(0, 2, 4), (2, 4, 3)]
    tail = spans[1]
    assert sorted(sorted(g.readers) for g in tail.groups) == [[0, 1, 2], [3]]


def test_shorter_query_leaves_group_at_its_mask():
    # q1 reads two columns; the rest read four. Only blocks the reference
    # masks for everyone are skipped entirely.
    tables = [[5, 6], [5, 6, 7, 8], [5, 6, 7, 8], [5, 6, 7, 8]]
    spans = shared_page.plan_spans(tables, BS, [32, 64, 64, 64])
    assert [(s.c0, s.c1, s.width) for s in spans] == [(0, 2, 4), (2, 4, 3)]


def test_schedule_reads_each_shared_block_once_for_all_readers():
    tables, lengths = tables_with_tail(3, [1, 1, 1, 1])
    reads = shared_page.schedule(shared_page.plan_spans(tables, BS, lengths))
    shared_reads = [r for r in reads if r.block in (0, 1, 2)]
    assert len(shared_reads) == 3
    assert all(r.readers == frozenset({0, 1, 2, 3}) for r in shared_reads)
    assert sum(1 for r in reads if len(r.readers) == 1) == 4  # private tails


def test_refusals():
    with pytest.raises(ValueError):
        shared_page.plan_spans([[0]], BS, [-1])
    with pytest.raises(ValueError):
        shared_page.plan_spans([[0]], 0, [5])
    with pytest.raises(ValueError):
        shared_page.plan_spans([[0]], BS, [33])  # one block cannot hold 33
    with pytest.raises(ValueError):
        shared_page.plan_spans([[0], [1]], BS, [5])


@pytest.mark.parametrize("encoding,dtype", [(F16, np.float16), (BF16, np.uint16),
                                            (F8E4M3, np.uint8)])
def test_shared_gather_bitwise_identical_to_private_gather(encoding, dtype):
    kv = encoded_layer(24, encoding, seed=3)
    # four queries: 3-block shared prefix, 2-block private tails
    shared = [3, 9, 14]
    tables = [shared + t for t in ([20, 4], [17, 22], [1, 11], [8, 15])]
    lengths = [80] * 4
    spans = shared_page.plan_spans(tables, BS, lengths)
    reader = shared_paged.SharedReader(kv)
    got = shared_paged.shared_gather(kv, spans, tables, lengths, encoding,
                                     reader=reader)
    for q, (k, v) in enumerate(got):
        rk, rv = vllm_paged.gather(kv, tables[q], lengths[q], encoding)
        assert np.array_equal(k.data["x"], rk.data["x"])
        assert np.array_equal(v.data["x"], rv.data["x"])
        assert k.shape == rk.shape and k.dim_order == rope.HF
        if encoding == F8E4M3:
            assert np.array_equal(k.data["scale"], rk.data["scale"])
    # every certified shared block crossed the fetch boundary once
    for block in shared:
        assert reader.fetches[block] == 1
    assert reader.total_fetches == 3 + 4 * 2


def test_attention_outputs_bitwise_identical():
    rng = np.random.default_rng(1)
    kv = layer(16, np.float16, seed=5)
    tables, lengths = tables_with_tail(2, [1, 1, 1, 1], start=0)
    spans = shared_page.plan_spans(tables, BS, lengths)
    got = shared_paged.shared_gather(kv, spans, tables, lengths, F16)
    q = rng.standard_normal((H, 4, D)).astype(np.float32)
    for qi, (k, v) in enumerate(got):
        rk, rv = vllm_paged.gather(kv, tables[qi], lengths[qi], F16)
        ref = shared_paged.attention_rows(q, rk.data["x"], rv.data["x"])
        out = shared_paged.attention_rows(q, k.data["x"], v.data["x"])
        assert np.array_equal(out, ref)


@pytest.mark.parametrize("encoding,dtype", [(F16, np.float16), (BF16, np.uint16),
                                            (F8E4M3, np.uint8)])
def test_fused_width4_bitwise_equal_to_serial_width1(encoding, dtype):
    """The arXiv bit-parity guard: one pinned tile stride for both arms, so
    each reader accumulates the identical rescaling sequence as its own
    serial pass — no argmax flips, no approximation."""
    rng = np.random.default_rng(7)
    kv = encoded_layer(24, encoding, seed=9)
    shared = [3, 9, 14]
    tables = [shared + t for t in ([20, 4], [17, 22], [1, 11], [8, 15])]
    lengths = [70, 80, 75, 80]  # ragged tails: partial last columns included
    queries = rng.standard_normal((4, H, 3, D)).astype(np.float32)
    reader = shared_paged.SharedReader(kv)
    out = shared_paged.fused_attention(
        kv, shared_page.plan_spans(tables, BS, lengths), tables, lengths,
        queries, encoding, reader=reader)
    for q in range(4):
        serial = shared_paged.fused_attention(
            kv, shared_page.plan_spans([tables[q]], BS, [lengths[q]]),
            [tables[q]], [lengths[q]], queries[q:q + 1], encoding)
        assert np.array_equal(out[q], serial[0])
    for block in shared:
        assert reader.fetches[block] == 1


@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_fp8_tiles_match_encoded_tensor_decode_bitwise(layout):
    h, bs, d = 2, 8, 16
    rows = np.tile(np.arange(256, dtype=np.uint8), h).reshape(h, bs, 2 * d)
    if layout == "NHD":
        rows = np.ascontiguousarray(rows.transpose(1, 0, 2)).transpose(1, 0, 2)
    scales = (vllm_paged._scales(0.75, h), vllm_paged._scales([0.3, 1.1], h))
    expected = [
        EncodedTensor(F8E4M3, (h, bs, d), data={"x": part, "scale": scale}).decode()
        for part, scale in zip((rows[..., :d], rows[..., d:]), scales, strict=True)
    ]
    k, v = shared_paged._decode_block(
        rows, F8E4M3, tuple(scale[:, None, None] for scale in scales)
    )
    rows.fill(0)  # A staging reader can overwrite the input as it fetches.
    for got, want in zip((k, v), expected, strict=True):
        assert got.flags.c_contiguous
        np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))


def test_fused_matches_direct_softmax():
    """The decomposition is the exact LSE merge: within fp tolerance it is
    the same function as a one-shot softmax over the concatenated KV."""
    rng = np.random.default_rng(11)
    kv = layer(16, np.float16, seed=13)
    tables, lengths = tables_with_tail(3, [1, 2, 1, 1], start=0)
    queries = rng.standard_normal((4, H, 2, D)).astype(np.float32)
    out = shared_paged.fused_attention(
        kv, shared_page.plan_spans(tables, BS, lengths), tables, lengths,
        queries, F16)
    for q in range(4):
        rk, rv = vllm_paged.gather(kv, tables[q], lengths[q], F16)
        ref = shared_paged.attention_rows(queries[q], rk.data["x"], rv.data["x"])
        assert np.allclose(out[q], ref, atol=1e-5)


def test_fused_refuses_bad_query_batch():
    kv = layer(4)
    tables, lengths = tables_with_tail(1, [1], start=0)
    queries = np.zeros((2, H, 1, D), np.float32)
    with pytest.raises(ValueError):
        shared_paged.fused_attention(
            kv, shared_page.plan_spans(tables, BS, lengths), tables, lengths,
            queries, F16)


def test_accounting_cold_cache_ratio():
    # cold: four private scans pay 4x the shared prefix; shared dispatch
    # pays the floor (unique blocks) exactly.
    tables, lengths = tables_with_tail(8, [1, 1, 1, 1])
    block_bytes = H * BS * 2 * D * 2
    out = shared_page.compare(tables, BS, lengths, block_bytes)
    assert out["shared"]["dram_reads"] == out["floor_blocks"] == 8 + 4
    assert out["private"]["dram_reads"] == 8 * 4 + 4
    assert out["read_ratio"] == pytest.approx((8 * 4 + 4) / 12)


def test_accounting_cache_hits_kill_the_case():
    # A resident set that already holds the working set satisfies scans
    # 2..4: private reads hit cache and shared-page reading buys nothing.
    tables, lengths = tables_with_tail(8, [1, 1, 1, 1])
    block_bytes = H * BS * 2 * D * 2
    working_set = shared_page.unique_reads(tables, BS, lengths)
    out = shared_page.compare(tables, BS, lengths, block_bytes,
                              resident_blocks=working_set)
    assert out["private"]["dram_reads"] == working_set
    assert out["private"]["hits"] == 8 * 4 + 4 - working_set
    assert out["shared"]["dram_reads"] == working_set
    assert out["read_ratio"] == pytest.approx(1.0)


def test_cli_plan_roundtrip(capsys):
    tables, lengths = tables_with_tail(2, [1, 1])
    job = {"block_tables": tables, "block_size": BS, "lengths": lengths,
           "block_bytes": 4096}
    assert shared_page._main(["plan", json.dumps(job)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["floor_blocks"] == 4
    assert out["spans"][0]["width"] == 2
    with pytest.raises(SystemExit):  # argparse rejects malformed JSON
        shared_page._main(["plan", "{"])
    assert shared_page._main(["plan", "{}"]) == 1


def test_batch_gather_uses_shared_dispatch_when_certified():
    # Live entry: certified sharing -> shared dispatch, floor fetch count,
    # bitwise-equal per-query outputs.
    kv = layer(24, np.float16, seed=7)
    shared = [3, 9, 14]
    tables = [shared + t for t in ([20, 4], [17, 22], [1, 11], [8, 15])]
    lengths = [80] * 4
    reader = shared_paged.SharedReader(kv)
    got = shared_paged.batch_gather(kv, tables, lengths, F16, reader=reader)
    assert reader.total_fetches == shared_page.unique_reads(
        tables, BS, lengths) == 3 + 4 * 2
    for q, (k, v) in enumerate(got):
        rk, rv = vllm_paged.gather(kv, tables[q], lengths[q], F16)
        assert np.array_equal(k.data["x"], rk.data["x"])
        assert np.array_equal(v.data["x"], rv.data["x"])


def test_batch_gather_falls_back_when_nothing_shared():
    # Disjoint tables: no certified group -> per-query path, reader unused.
    kv = layer(16, np.float16, seed=8)
    tables = [[0, 1], [2, 3], [4, 5], [6, 7]]
    lengths = [32] * 4
    reader = shared_paged.SharedReader(kv)
    got = shared_paged.batch_gather(kv, tables, lengths, F16, reader=reader)
    assert reader.total_fetches == 0
    for q, (k, v) in enumerate(got):
        rk, rv = vllm_paged.gather(kv, tables[q], lengths[q], F16)
        assert np.array_equal(k.data["x"], rk.data["x"])
        assert np.array_equal(v.data["x"], rv.data["x"])


def test_batch_gather_single_query_is_private():
    kv = layer(8, np.float16, seed=9)
    reader = shared_paged.SharedReader(kv)
    got = shared_paged.batch_gather(kv, [[0, 1, 2]], [48], F16, reader=reader)
    assert reader.total_fetches == 0
    rk, rv = vllm_paged.gather(kv, [0, 1, 2], 48, F16)
    assert np.array_equal(got[0][0].data["x"], rk.data["x"])
