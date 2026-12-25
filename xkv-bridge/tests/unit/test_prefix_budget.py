"""The rolling byte budget on the per-node prefix-snapshot cache.

PREFIX_CACHE_SLOTS bounds how many snapshots a prefill node keeps, not how
much host RAM they take: four snapshots of a long shared prefix can hold four
copies of the same gigabyte. The budget bounds the bytes; the oldest snapshot
still goes first, and a snapshot that alone exceeds the budget is never cached
(it would evict every other session's prefix and still sit over the line).
"""

import numpy as np

from xkv import cold_store, node, ssd_kv, wire
from xkv.tensor import F16, EncodedTensor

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


class _BoobyTrappedCold(cold_store.ColdLayers):
    """A ColdLayers stand-in that fails loudly if anything walks its layers."""

    def __getitem__(self, i):  # type: ignore[override]
        raise AssertionError("publish must never read a cold layer")

    def __len__(self) -> int:
        return 0


def _cold_snap(n_tokens):
    s = _snap(n_tokens, pairs=2)
    cold = _BoobyTrappedCold.__new__(_BoobyTrappedCold)  # no __init__: a pure stand-in
    return wire._Prefix(s.layout, s.tokens, cold, s.desc), s


def test_a_cold_seeded_snapshot_counts_tokens_only_and_is_never_read():
    cold, s = _cold_snap(10)
    cache = {}
    node._publish(cache, "n1", "cold", cold, slots=4)  # no budget: not even measured
    node._publish(cache, "n1", "k", _snap(10), slots=4,
                  budget_bytes=len(s.tokens) * 4 + _host_bytes(s))
    entries = cache["n1"]
    assert _host_bytes(entries["cold"]) == len(s.tokens)  # token bytes only
    assert list(entries) == ["cold", "k"]
    assert sum(_host_bytes(s) for s in entries.values()) <= len(s.tokens) * 4 + _host_bytes(_snap(10))


def test_publishing_alongside_cold_snapshots_without_a_budget_stays_slots_only():
    cache = {}
    cold, _s = _cold_snap(8)
    for i in range(6):
        node._publish(cache, "n1", f"k{i}", _snap(8), slots=4)
    node._publish(cache, "n1", "cold", cold, slots=4)
    node._publish(cache, "n1", "k6", _snap(8), slots=4)
    entries = cache["n1"]
    assert len(entries) == 4  # slots still bound the cache; the cold snapshot was never read
    assert list(entries) == ["k4", "k5", "cold", "k6"]


def test_without_a_budget_the_count_rule_is_unchanged():
    cache = {}
    snaps = [_snap(8) for _ in range(6)]
    for i, s in enumerate(snaps):
        node._publish(cache, "n1", "k%d" % i, s, slots=4)
    entries = cache["n1"]
    assert len(entries) == 4
    assert list(entries) == ["k2", "k3", "k4", "k5"]
