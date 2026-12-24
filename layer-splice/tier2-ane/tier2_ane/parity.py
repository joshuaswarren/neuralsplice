"""Bitwise verification outside the timed decode. Check every possible cut, not just accepted rows."""

import hashlib

import numpy as np


def cache_digest(mx, cache):
    """Hash logical state, not spare KV capacity."""
    from mlx_lm.models.cache import KVCache

    digest = hashlib.sha256()

    def walk(node):
        if node is None:
            digest.update(b'None')
            return
        if isinstance(node, (list, tuple)):
            digest.update(str(len(node)).encode())
            for item in node:
                walk(item)
            return
        if isinstance(node, (int, float)):
            digest.update(repr(node).encode())
            return
        digest.update(str((node.shape, node.dtype)).encode())
        digest.update(np.asarray(mx.contiguous(node).view(mx.uint8)))

    for layer in cache:
        if isinstance(layer, KVCache):  # In mlx-lm 0.32 state is the whole buffer, trimmed rows included.
            walk((layer.keys[..., :layer.offset, :], layer.values[..., :layer.offset, :]))
        else:
            walk(layer.state)
    return digest.hexdigest()


def restore(cache, checkpoints, keep):
    from mlx_lm.models.cache import KVCache

    states = iter(checkpoints[keep - 1])
    for layer in cache:
        if isinstance(layer, KVCache):
            layer.trim(len(checkpoints) - keep)
        else:
            layer.cache = next(states)  # What exact_rows copied. mlx-lm 0.32 keeps more than this in state.


def check_rows(model, prompt, width):
    """Compare each full-width prediction and checkpoint against a serial cache at the same depth."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    from .exact_rows import exact_rows

    def prefill():
        cache = make_prompt_cache(model)
        model(mx.array([prompt[:-1]], dtype=mx.uint32), cache=cache)
        mx.eval([c.state for c in cache])
        return cache

    ids = [prompt[-1], *(prompt[i % len(prompt)] for i in range(width))]
    serial = prefill()
    logits, hashes = [], []
    for token in ids:
        row = model(mx.array([[token]], dtype=mx.uint32), cache=serial)
        mx.eval(row)
        logits.append(np.asarray(row.view(mx.uint8)))
        hashes.append(cache_digest(mx, serial))
    for size in range(2, len(ids) + 1):
        cache = prefill()
        rows, checkpoints = exact_rows(model, ids[:size], cache)
        for i, row in enumerate(logits[:size]):
            actual = np.asarray(mx.contiguous(rows[:, i:i + 1]).view(mx.uint8))
            if not np.array_equal(actual, row):
                raise RuntimeError(f'raw logits differ at width {size}, row {i}; reject verifier')
        # Restore successively shorter prefixes. KV trim is relative to the current length.
        for keep in range(size, 0, -1):
            if keep < size:
                restore(cache, checkpoints[:keep + 1], keep)
            if cache_digest(mx, cache) != hashes[keep - 1]:
                raise RuntimeError(f'cache differs at width {size}, cut {keep}; reject verifier')
    return dict(rows=list(range(2, len(ids) + 1)), max_ulp=0, serial_cache_sha256=hashes)
