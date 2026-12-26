"""Check XKV-to-MLX layer placement through real wire streams, without MLX."""

import sys
from dataclasses import replace
from types import ModuleType

import numpy as np
import pytest

from xkv import wire
from xkv.engines import mlx_cache
from xkv.tensor import F32, encode


class KVCache:
    pass


class ArraysCache(list):
    def __init__(self, size):
        super().__init__([None] * size)


@pytest.fixture(autouse=True)
def offline_mlx(monkeypatch):
    mx = ModuleType("mlx.core")
    mx.array, mx.float32 = np.array, np.float32
    mlx = ModuleType("mlx")
    mlx.core = mx
    cache = ModuleType("mlx_lm.models.cache")
    cache.KVCache, cache.QuantizedKVCache, cache.ArraysCache = KVCache, object, ArraysCache
    for mod in (mlx, mx, cache):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)


def _sequence(n_kv, *, kv_layers=(), state_layers=()):
    n_tokens, dim = 3, 4
    fmt = wire.TensorFormat(F32)
    state_shapes = {"conv": [2, 4], "delta": [1, 2, 2]} if state_layers else {}
    desc = wire.Descriptor("layout-test", n_kv, 1, dim, dim, "split_half", 1e4, n_tokens, 0, fmt, fmt,
                           kv_layers=list(kv_layers), state_layers=list(state_layers), state_shapes=state_shapes)
    frames = []
    writer = wire.Writer(wire.collect(frames), desc)
    writer.tokens(np.arange(n_tokens))
    for layer in state_layers:
        writer.state(layer, "conv", np.full(state_shapes["conv"], 20 + layer, np.float32))
        writer.state(layer, "delta", np.full(state_shapes["delta"], 30 + layer, np.float32))
    for index, layer in enumerate(kv_layers or range(n_kv)):
        raw = np.full((1, n_tokens, dim), 10 + layer, np.float32)
        writer.layer(index, encode(raw, F32), encode(-raw, F32), 2)
    writer.end()
    return wire.read(b"".join(frames))


def _assert_kv(cache, layer, dtype):
    assert isinstance(cache, KVCache)
    keys, values, offset = cache.state
    assert keys.dtype == values.dtype == dtype
    expected = np.full((1, 1, 3, 4), 10 + layer, dtype)
    np.testing.assert_array_equal(keys, expected)
    np.testing.assert_array_equal(values, -expected)
    assert offset == 3


@pytest.mark.parametrize("kv_layers", [(), (2, 0, 1)], ids=["implicit", "permuted"])
def test_attention_only_cache_uses_model_layer_order(kv_layers):
    seq = _sequence(3, kv_layers=kv_layers)
    caches = mlx_cache.from_sequence(seq)
    assert len(caches) == 3
    for layer, cache in enumerate(caches):
        _assert_kv(cache, layer, np.float32)


@pytest.mark.parametrize(("kv_layers", "state_layers"), [((3, 0), (2, 1)), ((), (2,))],
                         ids=["interleaved", "implicit-kv-map"])
def test_hybrid_places_both_state_kinds_in_their_model_layers(kv_layers, state_layers):
    seq = _sequence(2, kv_layers=kv_layers, state_layers=state_layers)
    caches = mlx_cache.from_sequence(seq, dtype=np.float16)
    assert len(caches) == 2 + len(state_layers)
    for layer, cache in enumerate(caches):
        if layer not in state_layers:
            _assert_kv(cache, layer, np.float16)
            continue
        assert isinstance(cache, ArraysCache)
        conv, delta = cache
        assert conv.dtype == np.float16 and delta.dtype == np.float32
        np.testing.assert_array_equal(conv, np.full((1, 2, 4), 20 + layer, np.float16))
        np.testing.assert_array_equal(delta, np.full((1, 1, 2, 2), 30 + layer, np.float32))


@pytest.mark.parametrize(("kv_layers", "state_layers"), [((1, 2), ()), ((0, 2), ()), ((), (3,))],
                         ids=["layer-slice", "gap", "recurrent-gap"])
def test_full_import_rejects_sparse_maps_before_converting_tensors(monkeypatch, kv_layers, state_layers):
    seq = _sequence(2, kv_layers=kv_layers, state_layers=state_layers)
    monkeypatch.setattr(mlx_cache, "to_mlx", lambda *_: pytest.fail("converted a sparse cache"))
    with pytest.raises(ValueError, match=r"requires model layers 0\.\.[12] exactly once"):
        mlx_cache.from_sequence(seq)


def test_in_memory_sequence_must_supply_every_mapped_kv_pair():
    seq = _sequence(2)
    with pytest.raises(ValueError, match="expected 2 KV pairs"):
        mlx_cache.from_sequence(replace(seq, k=seq.k[:1], v=seq.v[:1]))
