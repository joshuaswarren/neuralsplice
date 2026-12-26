"""The digest that names a shared prefix, with every tensor hashed on a thread of its own.

Both nodes hash the whole encoded prefix on every request that shares one: the prefill node before
it sends the descriptor, the decode node after the last byte. `wire.prefix_digest` is one SHA-256
stream, so one core sets the pace. Here each tensor has a SHA-256 of its own, and the digest is

    TAG + SHA-256(layout JSON, token IDs, SHA-256 of each layer's K and V in order)[:28]

It covers the same bytes. The tag tells the two forms apart, so nodes of different versions still
work together. A decode node that reads this form says so in the digest it advertises, NOTHING_HELD
when it holds no prefix. An older prefill node finds no match there and answers with a
`wire.prefix_digest`, which the decode node then checks as such. An older decode node never sends
the tag and never gets it back.
"""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np

from . import wire

TAG = b"XKt1"
NOTHING_HELD = TAG + bytes(28)
THREADS = min(8, os.cpu_count() or 1)
_INLINE_BYTES = 4 << 20  # hashed in a few ms: less than the threads would save


def per_tensor(digest: str) -> bool:
    """Whether a hex digest has the form above."""
    return digest.startswith(TAG.hex())


def compute(desc: wire.Descriptor, tokens, ks, vs, like: str) -> str:
    """The digest of the first `desc.tail_offset_tokens` tokens, in the form that `like` has."""
    if not per_tensor(like):
        return wire.prefix_digest(desc, tokens, ks, vs)
    end = desc.tail_offset_tokens
    tensors = [wire.slice_tokens(t, 0, end) for pair in zip(ks, vs, strict=True) for t in pair]

    def digest(t) -> bytes:
        h = hashlib.sha256()
        for part in wire._tensor_parts(t):
            h.update(part)  # hashlib and the copy behind a strided part both release the GIL
        return h.digest()

    root = hashlib.sha256(replace(desc, n_tokens=end, prefix_hash="", next_token=-1, extra={}).to_json())
    root.update(np.ascontiguousarray(tokens[:end], dtype="<u4"))
    if THREADS < 2 or sum(a.nbytes for t in tensors for a in t.data.values()) <= _INLINE_BYTES:
        digests = map(digest, tensors)
    else:
        with ThreadPoolExecutor(min(THREADS, len(tensors)), thread_name_prefix="xkv-digest") as pool:
            digests = list(pool.map(digest, tensors))
    for d in digests:
        root.update(d)
    return (TAG + root.digest()[:28]).hex()
