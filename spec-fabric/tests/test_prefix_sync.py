"""Exact prefix matching at chunk, optimism, and commit boundaries."""

import random

import pytest

from specfabric.adapters import _PREFIX_COMPARE_BLOCK, _matching_fed_prefix


@pytest.mark.parametrize("divergence", [0, 1, 2047, 2048, 2049, 4095, 6143, 6144, 6145])
def test_keeps_first_mismatch_but_never_caches_pending_anchor(divergence):
    context = list(range(6145))
    fed = context + [80_001, 80_002]
    fed[divergence] = 90_000
    assert _matching_fed_prefix(fed, context, want=len(context) - 1) == min(divergence, 6144)


def test_chunked_prefix_matches_scalar_oracle_for_partial_and_optimistic_caches():
    rng = random.Random(207)
    for i in range(200):
        base = [rng.randrange(151936) for _ in range(3 * _PREFIX_COMPARE_BLOCK + 11)]
        context = base[:rng.randrange(1, len(base) + 1)]
        fed = base[:rng.randrange(len(base) + 1)]
        if i % 3 == 0 and fed:
            fed[rng.randrange(len(fed))] = 200_000
        if i % 5 == 0:
            fed.extend([400_041, 400_042])
        want = len(context) - 1
        expected = next((i for i, (a, b) in enumerate(zip(fed, context)) if a != b), min(len(fed), len(context)))
        assert _matching_fed_prefix(fed, context, want) == min(expected, want)
