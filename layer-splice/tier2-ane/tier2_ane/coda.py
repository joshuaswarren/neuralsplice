"""Asynchronous page selection for a sparse target, never a substitute for dense attention."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import numpy as np

from .backend import NpuConductorBackend
from .horizon import WIDTH


def _matrix(rows, name):
    rows = np.asarray(rows, dtype=np.float32, order='C')
    if rows.ndim != 2 or rows.shape[1] != WIDTH or not len(rows):
        raise ValueError(f'{name} must have nonempty rows of width {WIDTH}')
    if not np.isfinite(rows).all() or np.max(np.abs(rows)) > np.finfo(np.float16).max:
        raise ValueError(f'{name} must be finite and within fp16 range')
    return rows


def _scores(keys, query):
    # Each contiguous inner sum has the same tree for one page or many. BLAS changes trees with shape.
    scores = np.zeros(len(keys), dtype=np.float32)
    for head in query:
        scores += np.maximum((keys * head).sum(axis=1), 0)
    return scores


def _best(pages, scores, k):
    return np.lexsort((pages, -scores))[:k]


def exact_topk(summaries, query, k):
    """The sparse target sums positive fp32 dots, breaks ties by age, and attends in page order."""
    keys = _matrix(summaries, 'summaries')
    scores = _scores(keys, _matrix(query, 'query'))
    return np.sort(_best(np.arange(len(keys)), scores, max(0, k)))


class _Bounds:
    """Compress the frozen keys once. Bound each omitted residual independently of the device."""

    def __init__(self, keys):
        keys = keys.astype(np.float64)
        # Sample across the full range of RoPE offsets. The proof does not require a good fit.
        sample = np.linspace(0, len(keys) - 1, min(64, len(keys)), dtype=int)
        self.basis, _ = np.linalg.qr(keys[sample].T)
        self.coeff = keys @ self.basis
        residual = keys - self.coeff @ self.basis.T
        # Even a serial fp32 score has <= 256 products, 255 adds and 256 head adds.
        # gamma(767) < 0.000046. Include fp64 reconstruction error and flushed subnormals.
        self.radius = np.linalg.norm(residual, axis=1) + 0.0001 * np.linalg.norm(keys, axis=1)

    def upper(self, shard, query):
        q = query.astype(np.float64)
        approx = (q @ self.basis) @ self.coeff[shard].T
        error = np.linalg.norm(q, axis=1)[:, None] * self.radius[shard]
        return np.maximum(approx + error, 0).sum(axis=0) + 1e-30


def _certify(keys, upper, query, nomination, k):
    # An arbitrary device error can only lower the initial cutoff and increase exact work.
    seed = np.argpartition(-nomination, k - 1)[:k]
    scores = _scores(keys[seed], query)
    uncertain = upper >= scores.min()
    uncertain[seed] = False
    extra = np.flatnonzero(uncertain)
    if len(extra):
        scores = np.concatenate((scores, _scores(keys[extra], query)))
        seed = np.concatenate((seed, extra))
    best = _best(seed, scores, k)
    return seed[best], scores[best], len(seed)


class Coda:
    """One immutable snapshot of complete pages. Rebuild on rewind or a new generation."""

    def __init__(self, backend: NpuConductorBackend, summaries, *, request, layer, group, generation):
        self.backend = backend
        self.keys = _matrix(summaries, 'summaries').copy()
        self.keys.flags.writeable = False
        self.bounds = _Bounds(self.keys)
        self.identity = (request, layer, group, generation)
        self.missed = self.last_rescored = 0
        self.pending = ()
        self.current = None

    def __enter__(self):
        tiles = (len(self.keys) + WIDTH - 1) // WIDTH
        count = min(self.backend.engines, tiles)
        if count < 1:
            raise ValueError('Coda requires at least one engine')
        self.shards = []
        with ExitStack() as stack:
            for engine in range(count):
                first = tiles * engine // count
                last = tiles * (engine + 1) // count
                projects = []
                for tile in range(first, last):
                    keys = self.keys[tile * WIDTH:(tile + 1) * WIDTH]
                    weights = np.zeros((WIDTH, WIDTH), dtype=np.float16)
                    weights[:, :len(keys)] = keys.T
                    projects.append(stack.enter_context(self.backend.resident(weights, engine, tile - first)))
                self.shards.append((slice(first * WIDTH, last * WIDTH), projects))
            self.pool = stack.enter_context(ThreadPoolExecutor(max_workers=count, thread_name_prefix='coda'))
            self.stack = stack.pop_all()
        return self

    def __exit__(self, *_):
        with self.stack:
            for job in self.pending:
                job.result()  # Surface even late device faults before releasing the programs.

    def _score(self, shard, projects, query, k):
        keys = self.keys[shard]
        scores = np.zeros(len(projects) * WIDTH, dtype=np.float32)
        for row in query.astype(np.float16):
            for i, project in enumerate(projects):
                raw = project(row)
                if raw.shape != (WIDTH,) or not np.isfinite(raw).all():
                    return None
                scores[i * WIDTH:(i + 1) * WIDTH] += np.maximum(raw, 0)
        upper = self.bounds.upper(shard, query)
        pages, exact, rescored = _certify(keys, upper, query, scores[:len(keys)], min(k, len(keys)))
        return pages + shard.start, exact, rescored

    def start(self, query, k):
        query = _matrix(query, 'query').copy()
        if len(query) > WIDTH or not 0 < k <= len(self.keys):
            raise ValueError('expected at most 256 heads and a positive page budget within the snapshot')
        self.current = None
        if not all(job.done() for job in self.pending):
            self.missed += 1
            return None
        for job in self.pending:
            job.result()
        self.query, self.k = query, k
        self.pending = tuple(self.pool.submit(self._score, *shard, query, k) for shard in self.shards)
        self.current = self.pending
        return self.current

    def finish(self, ticket, query, *, request, layer, group, generation):
        """Consume once, or return None for the original target selector. Never wait at a token boundary."""
        if ticket is None or ticket is not self.current:
            return None
        self.current = None
        if self.identity != (request, layer, group, generation):
            return None
        if not np.array_equal(self.query.view(np.uint32), np.asarray(query, dtype=np.float32).view(np.uint32)):
            return None
        if not all(job.done() for job in ticket):
            self.missed += 1
            return None
        results = [job.result() for job in ticket]
        if any(result is None for result in results):
            return None
        pages, scores, counts = zip(*results, strict=True)
        self.last_rescored = sum(counts)
        if len(pages) == 1:
            return np.sort(pages[0])
        candidates = np.concatenate(pages)
        return np.sort(candidates[_best(candidates, np.concatenate(scores), self.k)])


CODA_KV_PAGES = 64
CODA_KV_FEAT_DIM = 32
_CODA_MAX_CONTEXT = 262144.0


def featurize_kv_pages(
    summaries: np.ndarray,
    query: np.ndarray,
    *,
    context_tokens: int = 32768,
    hit_streaks: np.ndarray | None = None,
) -> np.ndarray:
    """Build (N_pages, 32) float32 importance features for Coda sparse-KV scoring (32K-262K ctx)."""
    keys = _matrix(summaries, 'summaries')
    q = _matrix(query, 'query')
    n_pages = len(keys)
    q_mean = q.mean(axis=0)
    q_norm = float(np.linalg.norm(q_mean)) + 1e-6

    feats = np.zeros((n_pages, CODA_KV_FEAT_DIM), dtype=np.float32)
    # [0..15]: 16 block-wise positive query-key dot projections (16 dims per block).
    prod_blocks = (keys.reshape(n_pages, 16, 16) * q_mean.reshape(1, 16, 16)).sum(axis=2)
    feats[:, 0:16] = np.clip(np.maximum(prod_blocks, 0.0) / q_norm, -8.0, 8.0)

    # [16..23]: multi-head dot-product and norm statistics.
    head_dots = keys @ q.T
    pos_dots = np.maximum(head_dots, 0.0)
    key_norms = np.linalg.norm(keys, axis=1) + 1e-6
    feats[:, 16] = np.clip(pos_dots.mean(axis=1) / q_norm, 0.0, 8.0)
    feats[:, 17] = np.clip(pos_dots.max(axis=1) / q_norm, 0.0, 8.0)
    feats[:, 18] = np.clip(head_dots.min(axis=1) / q_norm, -8.0, 8.0)
    feats[:, 19] = np.clip(head_dots.mean(axis=1) / (key_norms * q_norm), -1.0, 1.0)
    feats[:, 20] = np.clip(np.log1p(key_norms), 0.0, 8.0)
    feats[:, 21] = (head_dots > 0).mean(axis=1).astype(np.float32)
    feats[:, 22] = np.clip(keys.mean(axis=1), -4.0, 4.0)
    feats[:, 23] = np.clip(keys.std(axis=1), 0.0, 4.0)

    # [24..31]: context position, sink/recency anchors, and lifecycle cues across 32K-262K.
    idx = np.arange(n_pages, dtype=np.float32)
    denom = float(max(n_pages - 1, 1))
    feats[:, 24] = idx / denom
    feats[:, 25] = np.log1p((n_pages - 1) - idx) / np.float32(np.log1p(_CODA_MAX_CONTEXT))
    feats[:, 26] = (idx < 4).astype(np.float32)
    feats[:, 27] = (idx >= max(0, n_pages - 8)).astype(np.float32)
    feats[:, 28] = np.float32(np.clip(np.log2(max(context_tokens, 1024) / 1024.0) / 8.0, 0.0, 1.5))
    if hit_streaks is not None:
        streaks = np.asarray(hit_streaks, dtype=np.float32)
        if streaks.shape != (n_pages,):
            raise ValueError(f'hit_streaks must have shape ({n_pages},)')
        feats[:, 29] = np.clip(streaks / 16.0, 0.0, 1.0)
    feats[:, 30] = np.argsort(np.argsort(key_norms)).astype(np.float32) / denom
    feats[:, 31] = 1.0
    return feats


def score_pages_via_hub(
    client,
    page_features: np.ndarray,
    *,
    slot: str = 'coda_kv_scorer',
    timeout_ms: int | None = None,
) -> tuple[np.ndarray, int]:
    """Score (N_pages, 32) KV pages in 64-page NHWC batches over hailo-hub to amortize USB RTT."""
    feats = np.asarray(page_features, dtype=np.float32)
    if feats.ndim != 2 or feats.shape[1] != CODA_KV_FEAT_DIM or len(feats) == 0:
        raise ValueError(f'page_features must have shape (N, {CODA_KV_FEAT_DIM}) with N > 0')
    if not np.isfinite(feats).all():
        raise ValueError('page_features must be finite')

    n_pages = len(feats)
    out = np.empty(n_pages, dtype=np.float32)
    total_us = 0
    buf = np.zeros((1, CODA_KV_PAGES, 1, CODA_KV_FEAT_DIM), dtype='<f4')
    expected_bytes = CODA_KV_PAGES * 4

    for start in range(0, n_pages, CODA_KV_PAGES):
        chunk = feats[start:start + CODA_KV_PAGES]
        count = len(chunk)
        buf.fill(0.0)
        buf[0, :count, 0, :] = chunk
        raw, infer_us = client.hub_infer(slot, buf, timeout_ms=timeout_ms)
        if len(raw) != expected_bytes:
            raise ValueError(f'unexpected coda_kv_scorer output bytes: got {len(raw)}, expected {expected_bytes}')
        scores = np.frombuffer(raw, dtype='<f4').reshape(CODA_KV_PAGES)
        if not np.isfinite(scores[:count]).all():
            raise ValueError('non-finite coda_kv_scorer output')
        out[start:start + count] = scores[:count]
        total_us += infer_us
    return out, total_us
