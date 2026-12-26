"""mlx-lm prompt caches <-> EncodedTensor.

mlx-lm 0.32 (mlx_lm/models/cache.py): KVCache.state = (keys, values, offset),
keys [B, H_kv, S_alloc, D] post-RoPE in HF head-dim order, grown in steps of
256. QuantizedKVCache.state = ((wq, scales, biases) for K, same for V, offset,
group_size, bits), mx.quantize affine layout.
"""

from __future__ import annotations

import numpy as np

from .. import codecs, rope
from ..tensor import BF16, F16, F32, MLX_AFFINE, Q8_0, EncodedTensor, walsh_hadamard

_SCALE_DTYPE_NAME = {F32: "float32", F16: "float16", BF16: "bfloat16"}
_DTYPE_NAME = {f"mlx.core.{name}": fmt for fmt, name in _SCALE_DTYPE_NAME.items()}


def _np(a, mx) -> np.ndarray:
    if a.dtype == mx.bfloat16:
        return np.array(a.view(mx.uint16))
    return np.array(a)


def _wire_rounding(mx, dtype, group, bits):
    # 3*(1+eps)-3 gives 4 eps with two roundings, 3 eps with fused multiply-add.
    eps = mx.finfo(dtype).eps
    q = mx.full((1, group * bits // 32), 3, dtype=mx.uint32)
    s = mx.array([[1 + eps]], dtype=dtype)
    b = mx.array([[-3]], dtype=dtype)
    return mx.dequantize(q, s, b, group_size=group, bits=bits)[0, 0].item() == 4 * eps


def from_mlx(caches, batch: int = 0) -> tuple[list[EncodedTensor], list[EncodedTensor]]:
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache, QuantizedKVCache

    ks, vs = [], []
    packed = {}
    for c in caches:
        if c.keys is None or c.values is None:
            raise ValueError("empty cache layer")
        n = c.offset
        if isinstance(c, QuantizedKVCache):
            fmt = (c.keys[1].dtype, c.group_size, c.bits)
            if fmt not in packed:
                packed[fmt] = _wire_rounding(mx, *fmt)
            for parts, out in ((c.keys, ks), (c.values, vs)):
                if not packed[fmt]:
                    # XKV v1 can't encode fused arithmetic. Preserve the device's values instead.
                    sliced = (p[batch, :, :n] for p in parts)
                    x = mx.dequantize(*sliced, group_size=c.group_size, bits=c.bits)
                    out.append(EncodedTensor(_DTYPE_NAME[str(x.dtype)], tuple(x.shape), rope.HF, 0, {"x": _np(x, mx)}))
                    continue
                wq, s, b = (_np(p[batch, :, :n, :], mx) for p in parts)
                d = wq.shape[-1] * 32 // c.bits
                out.append(
                    EncodedTensor(
                        MLX_AFFINE,
                        (wq.shape[0], n, d),
                        rope.HF,
                        0,
                        {"wq": wq, "scales": s, "biases": b},
                        {"group_size": c.group_size, "bits": c.bits, "scale_dtype": _DTYPE_NAME[str(parts[1].dtype)]},
                    )
                )
        elif isinstance(c, KVCache):
            for arr, out in ((c.keys, ks), (c.values, vs)):
                x = arr[batch, :, :n, :]
                enc = _DTYPE_NAME[str(x.dtype)]
                out.append(EncodedTensor(enc, tuple(x.shape), rope.HF, 0, {"x": _np(x, mx)}))
        else:
            raise TypeError(f"unsupported cache {type(c).__name__}")
    return ks, vs


def from_sequence(seq, dtype=None):
    """Import a whole XKV sequence as mlx-lm caches in model layer order.

    Wire KV indices can differ from model layer IDs even without recurrent
    state. A sparse layer slice cannot stand in for a whole mlx-lm cache.
    Hybrid layers keep the conv window in dtype and the delta state in float32.
    """
    d = seq.desc
    kv_layers = d.kv_layers or range(d.n_layer)
    count = d.n_layer + len(d.state_layers)
    if len(kv_layers) != d.n_layer or sorted((*kv_layers, *d.state_layers)) != list(range(count)):
        raise ValueError(f"MLX cache import requires model layers 0..{count - 1} exactly once")
    if len(seq.k) != d.n_layer or len(seq.v) != d.n_layer:
        raise ValueError(f"MLX cache import expected {d.n_layer} KV pairs")

    kv = to_mlx(seq.k, seq.v, dtype)
    if not d.kv_layers and not d.state_layers:
        return kv
    caches = [None] * count
    for layer, c in zip(kv_layers, kv, strict=True):
        caches[layer] = c
    if d.state_layers:
        import mlx.core as mx
        from mlx_lm.models.cache import ArraysCache

        for layer in d.state_layers:
            c = ArraysCache(size=2)
            c[0] = mx.array(seq.states[layer]["conv"])[None].astype(dtype or mx.float32)
            c[1] = mx.array(seq.states[layer]["delta"])[None]
            caches[layer] = c
    return caches


def to_mlx(ks: list[EncodedTensor], vs: list[EncodedTensor], dtype=None):
    """Build mlx-lm caches. Keep MLX_AFFINE blocks in a QuantizedKVCache only
    when both tensors are unrotated in HF order and this backend agrees with
    XKV's two-round dequantization. Otherwise use the wire codec to expand the
    blocks and undo any layout transforms.
    Q8_0 blocks in HF order dequantize on the device, with any Hadamard rotation
    undone there too. Dense caches are cast to dtype (default float32)."""
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache, QuantizedKVCache

    dtype = dtype or mx.float32
    caches = []
    # Scope the probe to this import: a different device may serve the next one.
    packed = {}
    for k, v in zip(ks, vs, strict=True):
        n = k.shape[1]
        if k.encoding == MLX_AFFINE and (v.encoding != MLX_AFFINE or k.params != v.params):
            raise ValueError("an MLX quantized cache needs K and V in the same affine format")
        if (k.encoding == MLX_AFFINE and k.dim_order == v.dim_order == rope.HF
                and not (k.hadamard or v.hadamard)):
            group, bits = k.params["group_size"], k.params["bits"]
            scale_dtype = getattr(mx, _SCALE_DTYPE_NAME[k.params["scale_dtype"]])
            fmt = (scale_dtype, group, bits)
            if fmt not in packed:
                try:
                    packed[fmt] = _wire_rounding(mx, *fmt)
                except ValueError:
                    # The wire can describe a group size the backend can't probe.
                    packed[fmt] = False
            if packed[fmt]:
                c = QuantizedKVCache(group_size=group, bits=bits)
                c.keys, c.values = (_affine_parts(t, mx) for t in (k, v))
                c.offset = n
                caches.append(c)
                continue

        c = KVCache()
        c.state = (_float(k, mx, dtype), _float(v, mx, dtype), n)
        caches.append(c)
    return caches


def _float(t: EncodedTensor, mx, dtype):
    """[1, H, S, D] in dtype. Q8_0 in HF order crosses to the device as its int8 codes and f16 scales.
    Blocks still packed as received cross whole and split there: the host's strided copies of the two
    fields cost more than the rest of the decode.
    Unrotated, d * q is exact in float32 and rounds once to dtype, which a float16 product also does.
    Rotated, d * q goes through the chunk's Hadamard matrix in float32 (H·H = I), then rounds to dtype."""
    if t.encoding == Q8_0 and t.dim_order == rope.HF:
        n = t.hadamard
        w = dtype if not n and dtype in (mx.float16, mx.float32) else mx.float32
        d, qs = t.data["d"], t.data["qs"]
        rec = codecs.q8_0_records(d, qs)
        if rec is None:
            qs, d = mx.array(np.ascontiguousarray(qs)), mx.array(np.ascontiguousarray(d))[..., None]
        else:
            raw = mx.array(rec.view(np.uint8).reshape(*rec.shape, codecs.Q8_0_BLOCK_BYTES))
            qs, d = raw[..., 2:].view(mx.int8), raw[..., :2].view(mx.float16)
        x = qs.astype(w) * d.astype(w)
        if n:
            x = x.reshape(*t.shape[:-1], t.shape[-1] // n, n) @ mx.array(walsh_hadamard(n).T, mx.float32)
        return x.reshape(1, *t.shape).astype(dtype)
    return mx.array(t.decode())[None].astype(dtype)


def _affine_parts(t: EncodedTensor, mx):
    wq = mx.array(t.data["wq"])[None]
    sb = [mx.array(t.data[p])[None] for p in ("scales", "biases")]
    if t.params["scale_dtype"] == "bf16":
        sb = [a.view(mx.bfloat16) for a in sb]
    return (wq, *sb)
