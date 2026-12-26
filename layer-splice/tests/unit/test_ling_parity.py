"""Scalar and incremental parity checks for the Ling reference, no GPU."""

import math

import numpy as np
import pytest

from layersplice.ling_parity import BailingCSAIndexer, kda_recurrent_chunk, kda_safe_gate


def test_weighted_pool_then_layer_norm_then_block_first_rotary():
    indexer = BailingCSAIndexer()
    raw = np.array([[1, 2, 5, -3], [2, 0, 6, -1], [3, 1, 2, 1], [4, -1, 1, 2], [500, 500, 500, 500]])
    gates = np.array([[0, 1, 2, 0], [2, 1, 2, 0], [1, 1, 0, 0], [2, 0, 3, 0], [0, 0, 0, 0]])
    offset = np.array([[0, 0, 1, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]], dtype=np.float32)
    cos = np.array([[0.0], [1.0], [1.0], [1.0], [1.0]])
    sin = np.array([[1.0], [0.0], [0.0], [0.0], [0.0]])
    weight, bias = [2.0, 3.0, 4.0, 5.0], [1.0, -1.0, 0.25, -0.5]
    pooled = []
    for c in range(4):
        w = [math.exp(gates[t, c] + offset[t, c]) for t in range(4)]
        pooled.append(sum(w[t] * raw[t, c] for t in range(4)) / sum(w))
    mean = sum(pooled) / 4
    var = sum((p - mean) ** 2 for p in pooled) / 4
    aff = [(p - mean) / math.sqrt(var + 1e-6) * scale + shift
           for p, scale, shift in zip(pooled, weight, bias, strict=True)]
    keys = indexer.pool_keys(raw, gates, offset, cos, sin, weight, bias)
    np.testing.assert_allclose(keys, [[-aff[1], aff[0], aff[2], aff[3]]], rtol=2e-6, atol=2e-6)


def test_selection_scores_all_32_heads_and_only_complete_visible_groups():
    indexer = BailingCSAIndexer(topk_tokens=4)
    query = np.ones((32, 2), dtype=np.float32)
    query[-1] = [-1, 1]
    weights = np.ones(32, dtype=np.float32)
    weights[-1] = 8
    keys = np.array([[2.0, 0], [-20.0, 0], [200.0, 0]], dtype=np.float32)
    # Scores: 31*2 vs 8*20, with the third key incomplete and ineligible.
    # Use a nonzero segment start to catch anchoring at the global origin.
    assert indexer.select(query, weights, keys, segment_start=5, position=8) == [5, 6, 7, 8]
    assert indexer.select(query, weights, keys, segment_start=5, position=14) == [9, 10, 11, 12, 13, 14]
    assert indexer.select(query, weights, keys, segment_start=5, position=16) == [13, 14, 15, 16]


@pytest.mark.parametrize("seed,length", [(18, 3), (926, 8), (42, 17), (1809, 38)])
def test_csa_cached_prefill_and_decode_match_scalar_causal_rule(seed, length):
    rng = np.random.default_rng(seed)
    indexer = BailingCSAIndexer(topk_tokens=8)
    raw, gates = rng.normal(size=(2, length, 4)).astype(np.float32)
    ape = rng.normal(size=(4, 4)).astype(np.float32)
    theta = np.arange(length)[:, None] * np.array([[1.0, 0.3]])
    cos, sin = np.cos(theta), np.sin(theta)
    weight, bias = np.ones(4), np.zeros(4)
    query = rng.normal(size=(length, 32, 4)).astype(np.float32)
    head_weights = rng.normal(size=(length, 32)).astype(np.float32)
    prefill = indexer.pool_keys(raw, gates, ape, cos, sin, weight, bias)
    start = 11
    for i in range(length):
        complete = (i + 1) // 4
        decode = indexer.pool_keys(raw[:i+1], gates[:i+1], ape, cos[:i+1], sin[:i+1], weight, bias)
        np.testing.assert_allclose(prefill[:complete], decode, atol=1e-7)
        scores = [sum(float(head_weights[i, h]) * max(0, np.dot(query[i, h], prefill[j])) for h in range(32))
                  for j in range(complete)]
        kept = sorted(range(complete), key=lambda j: (-scores[j], j))[:2]
        want = [start + 4 * j + k for j in sorted(kept) for k in range(4)]
        want.extend(range(start + complete * 4, start + i + 1))
        kwargs = dict(segment_start=start, position=start+i)
        assert indexer.select(query[i], head_weights[i], prefill, **kwargs) == want
        assert indexer.select(query[i], head_weights[i], decode, **kwargs) == want


def test_kda_safe_gate_matches_fla_formula_not_clamp():
    values = np.array([[[-40.0, 40.0, 0.0], [0.25, 0.5, 1.0]]], dtype=np.float32)
    rates, bias = np.array([0.0, math.log(2)]), np.array([0, 0, 0, -0.25, 0.25, 0.5])
    want = [[[-5.0 / (1.0 + math.exp(-math.exp(rates[h]) * (values[0, h, k] + bias[h * 3 + k])))
              for k in range(3)] for h in range(2)]]
    out = kda_safe_gate(values, rates, bias)
    np.testing.assert_allclose(out, want, atol=1e-7)
    assert np.all((out >= -5) & (out <= 0))
    assert out[0, 0, 1] == -5 and out[0, 0, 2] == -2.5
    assert out[0, 1, 1] > -5 and out[0, 1, 2] < out[0, 1, 1]


def test_kda_recurrent_checkpoint_resume_matches_full_and_scalar_updates():
    rng = np.random.default_rng(53)
    q, k = rng.normal(size=(2, 7, 2, 4)).astype(np.float32)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    v = rng.normal(size=(7, 2, 3)).astype(np.float32)
    beta = rng.uniform(size=(7, 2)).astype(np.float32)
    decay = kda_safe_gate(rng.normal(size=(7, 2, 4)), np.zeros(2), np.zeros(8))
    initial = np.zeros((2, 4, 3), dtype=np.float32)
    args = (q, k, v, beta, decay)
    full, final = kda_recurrent_chunk(*args, initial)
    first, checkpoint = kda_recurrent_chunk(*(a[:4] for a in args), initial)
    saved = checkpoint.copy()
    state, later = checkpoint, []
    for i in range(4, 7):
        output, state = kda_recurrent_chunk(*(a[i:i+1] for a in args), state)
        later.append(output)
    np.testing.assert_array_equal(saved, checkpoint)
    np.testing.assert_array_equal(np.concatenate([first, *later]), full)
    np.testing.assert_array_equal(state, final)
    # Independently compute a state output channel from the zero-state first step.
    want = sum(float(q[0, 0, j]) * float(k[0, 0, j]) * float(beta[0, 0]) * float(v[0, 0, 1])
               for j in range(4)) / math.sqrt(4)
    assert full[0, 0, 1] == pytest.approx(want, abs=1e-7)
