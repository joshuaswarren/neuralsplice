"""Width-certified shared-page reads over a vLLM paged KV layer.

vllm_paged.gather/scatter give per-sequence layout correctness; this module
adds the dispatch half of astra mechanism #5. Given a shared_page span plan
it walks spans in token order, fetches each certified block once, and serves
identical rows to every reader in the block's group — where a private
implementation scans the same pages once per query.

The math is unchanged on purpose: rows arrive per query in the query's own
token order and any consumer (attention included) sees the same tile order,
scale, mask and rounding as the per-query reference. Only the fetch pattern
differs, so per-query outputs are bitwise equal to private scans and the
only variable under test is memory traffic. Cache hits already satisfying
the reads kill the case — that verdict lives in shared_page.account, not in
row delivery.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import codecs, rope, shared_page
from ..tensor import F8E4M3, EncodedTensor
from . import vllm_paged


class SharedReader:
    """Fetches paged blocks on demand and counts physical fetches.

    `fetches[b]` is how many times block b crossed the fetch boundary; a
    certified shared block appears in the schedule once per span, so a
    correct dispatch fetches it once for the whole reader group.
    """

    def __init__(self, kv_layer: np.ndarray):
        self.layer = kv_layer
        self.fetches: dict[int, int] = {}

    def fetch(self, block: int) -> np.ndarray:
        self.fetches[block] = self.fetches.get(block, 0) + 1
        return self.layer[block]

    def _fetch_run(self, first: int, count: int) -> np.ndarray:
        """Return a basic-sliced view; telemetry still counts each page."""
        for block in range(first, first + count):
            self.fetches[block] = self.fetches.get(block, 0) + 1
        return self.layer[first:first + count]

    @property
    def total_fetches(self) -> int:
        return sum(self.fetches.values())


@dataclass(frozen=True, slots=True)
class _Run:
    column: int
    block: int
    count: int
    readers: frozenset[int]


def _compact(spans: list[shared_page.Span]) -> list[_Run]:
    """Coalesce adjacent physical IDs within a certified reader group.

    This is page-table compaction, not KV repacking: a run only names a
    view of existing pages. Spans, repeated IDs and slot order are preserved.
    """
    runs = []
    for span in spans:
        for group in span.groups:
            start = 0
            first = group.blocks[0]
            for i in range(1, len(group.blocks)):
                block = group.blocks[i]
                if block != first + i - start:
                    runs.append(_Run(span.c0 + start, first, i - start, group.readers))
                    first, start = block, i
            runs.append(_Run(span.c0 + start, first, len(group.blocks) - start, group.readers))
    return runs


def shared_gather(kv_layer: np.ndarray,
                  spans: list[shared_page.Span],
                  block_tables, lengths,
                  encoding: str,
                  k_scale=1.0, v_scale=1.0,
                  reader: SharedReader | None = None):
    """Per-query (K, V) from a shared-page dispatch.

    Returns one (k, v) pair of [H, n, D] EncodedTensors per query, built
    span-major so each certified block is fetched once. Bitwise identical
    to running vllm_paged.gather per query over the same layer.
    """
    shared_page.column_counts(block_tables, kv_layer.shape[2], lengths)
    return _gather_runs(kv_layer, _compact(spans), lengths, encoding,
                        k_scale, v_scale, reader)


def _gather_runs(kv_layer, runs, lengths, encoding, k_scale, v_scale, reader):
    if reader is None:
        reader = SharedReader(kv_layer)
    n_blocks, h, bs, two_d = kv_layer.shape
    if kv_layer.dtype != vllm_paged._DTYPES[encoding]:
        raise TypeError(f"{encoding} cache must be "
                        f"{np.dtype(vllm_paged._DTYPES[encoding])}, got {kv_layer.dtype}")
    d = two_d // 2
    # Final dense K and V are the only token-sized allocations. Write into
    # them directly instead of filling an interleaved arena then splitting it.
    outs = [(np.empty((h, n, d), dtype=kv_layer.dtype),
             np.empty((h, n, d), dtype=kv_layer.dtype)) for n in lengths]
    for run in runs:
        start = run.column * bs
        # Basic slicing views both HND and NHD pages without repacking.
        # Custom readers may stage one page at a time; keep their fetch hooks
        # and consume each tile before the next fetch. Scalar fetch also
        # retains NumPy's indexing semantics for nonstandard page IDs.
        if (run.count > 1 and type(reader) is SharedReader
                and 0 <= run.block <= n_blocks - run.count):
            pages = reader._fetch_run(run.block, run.count).transpose(1, 0, 2, 3)
            for q in run.readers:
                k, v = outs[q]
                full, tail = divmod(min(lengths[q] - start, run.count * bs), bs)
                end = start + full * bs
                if full:
                    # Only split the destination's token axis; reshape is a
                    # view, even when other columns follow this run.
                    k[:, start:end].reshape(h, full, bs, d)[...] = pages[:, :full, :, :d]
                    v[:, start:end].reshape(h, full, bs, d)[...] = pages[:, :full, :, d:]
                if tail:
                    k[:, end:end + tail] = pages[:, full, :tail, :d]
                    v[:, end:end + tail] = pages[:, full, :tail, d:]
        else:
            for j in range(run.count):
                tile = reader.fetch(run.block + j)
                pk, pv = tile[..., :d], tile[..., d:]
                at = start + j * bs
                for q in run.readers:
                    k, v = outs[q]
                    n = min(bs, lengths[q] - at)
                    k[:, at:at + n] = pk[:, :n]
                    v[:, at:at + n] = pv[:, :n]

    scales = ((vllm_paged._scales(k_scale, h), vllm_paged._scales(v_scale, h))
              if encoding == F8E4M3 and lengths else None)
    result = []
    for n, (k, v) in zip(lengths, outs, strict=True):
        kd, vd = {"x": k}, {"x": v}
        if scales is not None:
            # Scales, like the output rows, are independent across slots.
            kd["scale"], vd["scale"] = scales[0].copy(), scales[1].copy()
        result.append((EncodedTensor(encoding, (h, n, d), rope.HF, 0, kd),
                       EncodedTensor(encoding, (h, n, d), rope.HF, 0, vd)))
    return result


def _decode_block(rows: np.ndarray, encoding: str, fp8_scales):
    """One block's [H, BS, 2D] rows as decoded float32 K and V [H, BS, D]."""
    h, bs, two_d = rows.shape
    d = two_d // 2
    k_rows, v_rows = rows[..., :d], rows[..., d:]
    if encoding == F8E4M3:
        # The lookup owns its result, even when a reader reuses its page buffer.
        # Keep the same C layout for the attention reduction as EncodedTensor.
        k = np.ascontiguousarray(codecs.f8e4m3_decode(k_rows))
        v = np.ascontiguousarray(codecs.f8e4m3_decode(v_rows)).reshape(h, bs, d)
        k *= fp8_scales[0]
        v *= fp8_scales[1]
        return k, v
    k = EncodedTensor(encoding, (h, bs, d), rope.HF, 0,
                      {"x": np.ascontiguousarray(k_rows)})
    v = EncodedTensor(encoding, (h, bs, d), rope.HF, 0,
                      {"x": np.ascontiguousarray(v_rows)})
    return k.decode(), v.decode()


def _tile_update(state, q: np.ndarray, k_tile: np.ndarray, v_tile: np.ndarray,
                 n_rows: int, scale: float) -> None:
    """One online-softmax step over a KV tile, in place.

    state = [m, l, O]: running max [H, M, 1], unnormalized weight sum
    [H, M, 1], unnormalized output accumulator [H, M, D]. This is the exact
    LSE merge applied incrementally: identical tiles in identical order give
    bitwise-identical accumulators, so a shared tile consumed by B readers
    keeps each reader bitwise-equal to its own serial pass.
    """
    m, l, o = state
    s = np.einsum("hmd,hsd->hms", q, k_tile[:, :n_rows]) * scale
    m_new = np.maximum(m, s.max(axis=-1, keepdims=True))
    alpha = np.exp(m - m_new)
    p = np.exp(s - m_new)
    o *= alpha
    o += np.einsum("hms,hsd->hmd", p, v_tile[:, :n_rows])
    l *= alpha
    l += p.sum(axis=-1, keepdims=True)
    m[:] = m_new


def fused_attention(kv_layer: np.ndarray,
                    spans: list[shared_page.Span],
                    block_tables, lengths,
                    queries: np.ndarray,
                    encoding: str,
                    k_scale=1.0, v_scale=1.0,
                    reader: SharedReader | None = None):
    """Fused shared-page attention: Hydragen/RelayAttention decomposition.

    Queries [B, H, M, D] float32; returns [B, H, M, D] float32 attention
    output. The KV tile is pinned at one paged block for every query and
    every width, so each reader accumulates the identical rescaling
    sequence a B=1 serial pass would — the bit-parity guard from the
    arXiv brief. A certified block is fetched once and its tile updates all
    readers in its group (the shared-prefix GEMM); private tail blocks
    update the same per-reader state (the suffix pass). The final O/l is
    the exact merge — no pruning, no approximation.

    Per-reader score work stays per-query on purpose: the mechanism shares
    DRAM reads, and batching the score GEMM is a kernel detail that must
    not change per-query rounding.
    """
    if reader is None:
        reader = SharedReader(kv_layer)
    _, _, block_size, two_d = kv_layer.shape
    if kv_layer.dtype != vllm_paged._DTYPES[encoding]:
        raise TypeError(f"{encoding} cache must be "
                        f"{np.dtype(vllm_paged._DTYPES[encoding])}, got {kv_layer.dtype}")
    shared_page.column_counts(block_tables, block_size, lengths)
    q32 = np.ascontiguousarray(queries, dtype=np.float32)
    if q32.ndim != 4 or q32.shape[0] != len(block_tables):
        raise ValueError(f"queries must be [B, H, M, D] for {len(block_tables)} "
                         f"readers, got {q32.shape}")
    h, m_q, d = q32.shape[1:]
    scale = np.float32(1.0) / np.sqrt(np.float32(d))
    states = [[np.full((h, m_q, 1), -np.inf, np.float32),
               np.zeros((h, m_q, 1), np.float32),
               np.zeros((h, m_q, d), np.float32)]
              for _ in block_tables]
    # FP8 scales belong to the layer, not the page.
    fp8_scales = (
        (vllm_paged._scales(k_scale, kv_layer.shape[1])[:, None, None],
         vllm_paged._scales(v_scale, kv_layer.shape[1])[:, None, None])
        if encoding == F8E4M3 and spans else None
    )
    for span in spans:
        seen: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for group in span.groups:
            for j, block in enumerate(group.blocks):
                if block not in seen:
                    seen[block] = _decode_block(reader.fetch(block), encoding, fp8_scales)
                k_t, v_t = seen[block]
                c = span.c0 + j
                for q in group.readers:
                    n_rows = min(block_size, lengths[q] - c * block_size)
                    _tile_update(states[q], q32[q], k_t, v_t, n_rows, scale)
    return np.stack([st[2] / st[1] for st in states])


def batch_gather(kv_layer: np.ndarray, block_tables, lengths,
                 encoding: str, k_scale=1.0, v_scale=1.0,
                 reader: SharedReader | None = None):
    """The live multi-query gather over a paged layer.

    Plans the certified-width spans once and dispatches through
    `shared_gather` wherever the tables prove read sharing (a span group of
    width >= 2); a batch with no certified sharing runs the per-query
    `vllm_paged.gather` path instead, so it pays only for the plan. Returns
    one (k, v) pair per query — bitwise identical to W private gathers in
    either arm.
    """
    runs = _plan_batch(block_tables, kv_layer.shape[2], lengths)
    return _batch_with_plan(kv_layer, runs, block_tables, lengths, encoding,
                            k_scale, v_scale, reader)


def _plan_batch(block_tables, block_size, lengths) -> list[_Run] | None:
    spans = shared_page.plan_spans(block_tables, block_size, lengths)
    return _compact(spans) if any(s.width >= 2 for s in spans) else None


def _batch_with_plan(kv_layer, runs, block_tables, lengths, encoding,
                     k_scale, v_scale, reader):
    if runs is not None:
        return _gather_runs(kv_layer, runs, lengths, encoding, k_scale, v_scale, reader)
    return [vllm_paged.gather(kv_layer, table, n, encoding, k_scale, v_scale)
            for table, n in zip(block_tables, lengths, strict=True)]


def attention_rows(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Reference softmax attention over whole rows, float32 throughout.

    q [H, M, D], k and v [H, S, D] (decoded); returns [H, M, D]. Both arms
    of the row-equivalence gate run this exact function over their gathered
    rows, so identical inputs give bitwise-identical outputs.
    """
    scores = np.einsum("hmd,hsd->hms", q.astype(np.float32),
                       k.astype(np.float32)) / np.sqrt(q.shape[-1], dtype=np.float32)
    scores -= scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=-1, keepdims=True)
    return np.einsum("hms,hsd->hmd", weights, v.astype(np.float32))
