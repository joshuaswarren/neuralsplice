import numpy as np
import pytest
from conftest import require_mlx

from xkv.engines import mlx_cache
from xkv.tensor import F32, Q8_0, encode, q8_0_to_mlx_affine

mx = require_mlx()


@pytest.mark.parametrize(("bits", "group"), [(8, 64), (8, 32), (4, 64)])
def test_affine_decode_matches_mx_dequantize(bits, group):
    w = mx.array(np.random.default_rng(12).standard_normal((1, 2, 9, 128)).astype(np.float32))
    wq, s, b = mx.quantize(w, group_size=group, bits=bits)
    from mlx_lm.models.cache import QuantizedKVCache

    c = QuantizedKVCache(group_size=group, bits=bits)
    c.keys, c.values, c.offset = (wq, s, b), (wq, s, b), 9
    ks, _ = mlx_cache.from_mlx([c])
    ref = np.array(mx.dequantize(wq, s, b, group_size=group, bits=bits))[0]
    assert np.array_equal(ks[0].decode(), ref)


def test_q8_0_blocks_enter_mlx_without_rounding():
    from mlx_lm.models.cache import QuantizedKVCache

    x = np.random.default_rng(13).standard_normal((2, 9, 64)).astype(np.float32)
    q8 = encode(x, Q8_0)
    t = q8_0_to_mlx_affine(q8, "f32")
    (c,) = mlx_cache.to_mlx([t], [t])
    if isinstance(c, QuantizedKVCache):
        wq, s, b = (p[0] for p in c.keys)
        got = np.array(mx.dequantize(wq, s, b, group_size=32, bits=8))
    else:
        got = np.array(c.keys)[0]
    assert np.array_equal(got, q8.decode())


def test_float_cache_roundtrip_is_exact():
    x = np.random.default_rng(14).standard_normal((3, 5, 64)).astype(np.float32)
    caches = mlx_cache.to_mlx([encode(x, F32)], [encode(-x, F32)])
    ks, vs = mlx_cache.from_mlx(caches)
    assert np.array_equal(ks[0].decode(), x) and np.array_equal(vs[0].decode(), -x)
