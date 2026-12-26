"""Exercise wire-to-MLX import even on CI runners without MLX or a GPU."""

import sys
from types import ModuleType

import numpy as np
import pytest

from xkv import codecs, rope, wire
from xkv.engines import mlx_cache
from xkv.tensor import F32, MLX_AFFINE, EncodedTensor


class KVCache:
    pass


class QuantizedKVCache:
    def __init__(self, *, group_size, bits):
        self.group_size, self.bits = group_size, bits


@pytest.fixture
def backend(monkeypatch):
    mx = ModuleType("mlx.core")
    mx.float32, mx.uint32 = np.float32, np.uint32
    mx.array, mx.full, mx.finfo = np.array, np.full, np.finfo
    mx.calls, mx.fused, mx.unsupported = [], set(), set()

    def dequantize(wq, scales, biases, *, group_size, bits):
        fmt = (group_size, bits)
        mx.calls.append(fmt)
        if fmt in mx.unsupported:
            raise ValueError("unsupported group size")
        codes = codecs.mlx_affine_unpack(wq, bits).reshape(*scales.shape, group_size)
        if fmt in mx.fused:
            # For this small fixture float64 exactly represents the operations
            # before one float32 rounding, emulating a fused dequantizer.
            y = (scales.astype(np.float64)[..., None] * codes + biases[..., None]).astype(np.float32)
        else:
            product = scales[..., None] * codes.astype(scales.dtype)
            y = product + biases[..., None]
        return y.reshape(*wq.shape[:-1], -1)

    mx.dequantize = dequantize
    mlx = ModuleType("mlx")
    mlx.core = mx
    cache = ModuleType("mlx_lm.models.cache")
    cache.ArraysCache, cache.KVCache, cache.QuantizedKVCache = object, KVCache, QuantizedKVCache
    for mod in (mlx, mx, cache):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    return mx


def affine_sequence(*formats, k_layout=(rope.HF, 0), v_layout=(rope.HF, 0)):
    d, n = 64, 3
    shape = (1, n, d)
    eps = np.finfo(np.float32).eps

    def tensor(fmt, factor):
        s_shape = (1, n, d // fmt.group_size)
        # Use a varying code vector when testing layout so a permutation
        # cannot pass on a constant row.
        codes = np.full(shape, 3, np.uint8)
        if fmt.dim_order != rope.HF or fmt.hadamard:
            codes[:] = np.arange(d) % (1 << fmt.bits)
        return EncodedTensor(
            MLX_AFFINE, shape, fmt.dim_order, fmt.hadamard,
            data={"wq": codecs.mlx_affine_pack(codes, fmt.bits),
                  "scales": np.full(s_shape, factor * (1 + eps), np.float32),
                  "biases": np.full(s_shape, -3 * factor, np.float32)},
            params={"group_size": fmt.group_size, "bits": fmt.bits, "scale_dtype": F32},
        )

    fmts = [
        tuple(wire.TensorFormat(MLX_AFFINE, order, rotation, group_size=g, bits=b, scale_dtype=F32)
              for order, rotation in (k_layout, v_layout))
        for g, b in formats
    ]
    desc = wire.Descriptor("test", len(fmts), 1, d, d, "split_half", 1e4, n, 0, *fmts[0],
                           layer_formats=[wire.LayerFormats(k=k, v=v) for k, v in fmts])
    frames = []
    writer = wire.Writer(wire.collect(frames), desc)
    writer.tokens(np.arange(n))
    for layer, (k, v) in enumerate(fmts):
        writer.layer(layer, tensor(k, 1), tensor(v, 2), 2)
    writer.end()
    return wire.read(b"".join(frames))


def test_fused_receiver_preserves_wire_values_and_keeps_compatible_layers_packed(backend):
    backend.fused.add((32, 8))
    seq = affine_sequence((32, 8), (64, 4), (32, 8))
    caches = mlx_cache.from_sequence(seq)
    assert backend.calls == [(32, 8), (64, 4)]  # once per format, not per tensor or layer
    eps = np.finfo(np.float32).eps
    for layer in (0, 2):
        c = caches[layer]
        assert isinstance(c, KVCache)
        k, v, offset = c.state
        assert offset == 3
        np.testing.assert_array_equal(k, np.full((1, 1, 3, 64), 4 * eps, np.float32))
        np.testing.assert_array_equal(v, np.full((1, 1, 3, 64), 8 * eps, np.float32))
    # The same packed bytes yield 3 eps on the fused receiver, not 4 eps.
    fused = backend.dequantize(*(seq.k[0].data[p] for p in ("wq", "scales", "biases")),
                               group_size=32, bits=8)
    assert fused[0, 0, 0] == 3 * eps
    c = caches[1]
    assert isinstance(c, QuantizedKVCache)
    assert (c.offset, c.group_size, c.bits) == (3, 64, 4)
    for got, src in ((c.keys, seq.k[1]), (c.values, seq.v[1])):
        for part, field in zip(got, ("wq", "scales", "biases"), strict=True):
            np.testing.assert_array_equal(part, src.data[field][None])


def test_a_new_import_reprobes_the_backend(backend):
    seq = affine_sequence((32, 8))
    assert isinstance(mlx_cache.from_sequence(seq)[0], QuantizedKVCache)
    backend.fused.add((32, 8))
    assert isinstance(mlx_cache.from_sequence(seq)[0], KVCache)
    assert backend.calls == [(32, 8), (32, 8)]


@pytest.mark.parametrize("side", ["k", "v"])
@pytest.mark.parametrize("layout", [(rope.GGML_LLAMA_PERMUTED, 0), (rope.HF, 8),
                                    (rope.GGML_LLAMA_PERMUTED, 8)],
                         ids=["permuted", "rotated", "permuted-and-rotated"])
def test_affine_layout_transforms_use_canonical_dense_cache(backend, side, layout):
    # Even a receiver that matches the wire arithmetic cannot use these
    # codes directly: mlx-lm expects unrotated HF order for both cache planes.
    seq = affine_sequence((32, 8), **{f"{side}_layout": layout})
    affected = getattr(seq, side)[0]
    raw = codecs.mlx_affine_dequantize(affected.data["wq"], affected.data["scales"],
                                       affected.data["biases"], 32, 8, F32)
    assert not np.array_equal(raw, affected.decode())

    (cache,) = mlx_cache.from_sequence(seq)
    assert isinstance(cache, KVCache)
    assert backend.calls == []  # A rounding match cannot make a layout eligible.
    keys, values, offset = cache.state
    assert offset == seq.desc.n_tokens
    np.testing.assert_array_equal(keys, seq.k[0].decode()[None])
    np.testing.assert_array_equal(values, seq.v[0].decode()[None])


def test_rejected_native_group_uses_wire_decode(backend):
    backend.unsupported.add((16, 8))
    seq = affine_sequence((16, 8))
    (c,) = mlx_cache.from_sequence(seq)
    assert isinstance(c, KVCache) and backend.calls == [(16, 8)]
    k, v, offset = c.state
    assert offset == seq.desc.n_tokens
    np.testing.assert_array_equal(k[0], seq.k[0].decode())
    np.testing.assert_array_equal(v[0], seq.v[0].decode())
