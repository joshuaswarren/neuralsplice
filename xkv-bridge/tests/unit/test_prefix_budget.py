"""The rolling byte budget on the per-node prefix-snapshot cache.

PREFIX_CACHE_SLOTS bounds how many snapshots a prefill node keeps, not how
much host RAM they take: four snapshots of a long shared prefix can hold four
copies of the same gigabyte. The budget bounds the bytes; the oldest snapshot
still goes first, and a snapshot that alone exceeds the budget is never cached
(it would evict every other session's prefix and still sit over the line).
"""

import numpy as np

from xkv import node, ssd_kv, wire
from xkv.tensor import EncodedTensor, F16

H, D = 2, 8


def _snap(n_tokens, pairs=2):
    layers = []
    for _ in range(pairs):
        k = EncodedTensor(F16, (H, n_tokens, D), "hf", 0, {"x": np.full((H, n_tokens, D), 0.5, dtype="<f2")})
        v = EncodedTensor(F16, (H, n_tokens, D), "hf", 0, {"x": np.full((H, n_tokens, D), 0.5, dtype="<f2")})
        layers.append((k, v))
    tokens = np.arange(n_tokens, dtype="<u4").tobytes()
    return wire._Prefix((0, 1, (), 1, D, D, 0, 0.0, 0), tokens, layers)


def _host_bytes(s):
    return node._snapshot_host_bytes(s)


def test_host_bytes_counts_tokens_and_layer_arrays():
    s = _snap(10, pairs=2)
    expect = 10 * 4 + 2 * 2 * (H * 10 * D * 2)
    assert _host_bytes(s) == expect


def test_spilled_layers_count_tokens_only():
    s = _snap(10, pairs=2)
    spilled = ssd_kv.SpilledLayers.__new__(ssd_kv.SpilledLayers)  # layers live on disk
    out = wire._Prefix(s.layout, s.tokens, spilled, s.desc)
    assert _host_bytes(out) == len(s.tokens)


def test_budget_evicts_the_oldest_snapshot_first():
    cache = {}
    a, b, c = _snap(8), _snap(8), _snap(8)
    size = _host_bytes(a)
    budget = size * 2 + 1  # holds two snapshots, not three
    node._publish(cache, "n1", "a", a, slots=4, budget_bytes=budget)
    node._publish(cache, "n1", "b", b, slots=4, budget_bytes=budget)
    node._publish(cache, "n1", "c", c, slots=4, budget_bytes=budget)
    entries = cache["n1"]
    assert list(entries) == ["b", "c"]
    assert sum(_host_bytes(s) for s in entries.values()) <= budget


def test_a_snapshot_bigger_than_the_budget_is_never_cached():
    cache = {}
    a = _snap(8)
    big = _snap(400)
    budget = _host_bytes(a) * 2
    node._publish(cache, "n1", "a", a, slots=4, budget_bytes=budget)
    node._publish(cache, "n1", "big", big, slots=4, budget_bytes=budget)
    entries = cache["n1"]
    assert "big" not in entries
    assert _host_bytes(a) <= budget  # the small snapshot survived untouched


def test_an_oversized_snapshot_does_not_displace_its_own_key():
    cache = {}
    a, again = _snap(8), _snap(8)
    big = _snap(400)
    budget = _host_bytes(a) * 2
    node._publish(cache, "n1", "k", a, slots=4, budget_bytes=budget)
    node._publish(cache, "n1", "k", big, slots=4, budget_bytes=budget)
    node._publish(cache, "n1", "k", again, slots=4, budget_bytes=budget)
    entries = cache["n1"]
    assert list(entries) == ["k"]  # the oversized publish left the key, and the key ends on the good snapshot
    assert entries["k"] is again


def test_without_a_budget_the_count_rule_is_unchanged():
    cache = {}
    snaps = [_snap(8) for _ in range(6)]
    for i, s in enumerate(snaps):
        node._publish(cache, "n1", "k%d" % i, s, slots=4)
    entries = cache["n1"]
    assert len(entries) == 4
    assert list(entries) == ["k2", "k3", "k4", "k5"]
