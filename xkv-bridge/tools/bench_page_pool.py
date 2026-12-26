"""Measure the per-request allocation churn a PagePool removes, pooled vs fresh.

    python tools/bench_page_pool.py [--layers 28] [--heads 8] [--dim 128] [--tokens 16384] [--requests 6] [--warmup 1]

Each request builds the (layer x K,V) slot arrays wire.Reader builds for one
import of the given token count, writes every byte the way chunk delivery
does, then drops them — the lifecycle of a request whose tensors are imported
into GPU caches and released. The `fresh` arm allocates with np.empty, as the
reader does today; the `pooled` arm draws the same buffers from a shared
PagePool, where each array's death returns it for the next request.

Both arms write identical bytes; the delta in ms/request is the
allocation-plus-page-fault churn the pool removes. `pool hits` counts buffers
reissued instead of allocated; `retained` is what the freelists hold. At
128K-240K tokens (--tokens) a single f16 tensor is 0.5-1 GiB per layer pair,
so the churn grows with context length.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xkv import pagepool, wire
from xkv.tensor import BF16


def request(layers: int, heads: int, tokens: int, dim: int, alloc) -> list:
    """One import's slot tensors, every byte written as a chunk would write it."""
    fmt = wire.TensorFormat(BF16)
    tensors = []
    for _ in range(2 * layers):  # K and V per layer
        slot = wire._slot(fmt, heads, tokens, dim, alloc)
        for a in slot.arrays:
            a.fill(0)  # first touch faults fresh pages; recycled pages stay hot
        tensors.append(slot.tensor)
    return tensors


def arm(alloc, args) -> list[float]:
    times = []
    for _ in range(args.warmup + args.requests):
        t0 = time.perf_counter()
        tensors = request(args.layers, args.heads, args.tokens, args.dim, alloc)
        del tensors  # the request is done: buffers die here
        times.append(time.perf_counter() - t0)
    return times[args.warmup :]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--layers", type=int, default=28)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--tokens", type=int, default=16384)
    p.add_argument("--requests", type=int, default=6)
    p.add_argument("--warmup", type=int, default=1)
    args = p.parse_args()

    per_tensor = args.heads * args.tokens * args.dim * 2
    total = per_tensor * 2 * args.layers
    print(f"request: {args.layers} layers x K,V @ {args.heads}x{args.tokens}x{args.dim} bf16"
          f" = {2 * args.layers} arrays, {total / 2**20:.0f} MiB")

    fresh = arm(np.empty, args)
    pool = pagepool.PagePool()
    pooled = arm(pool.acquire, args)

    for name, times in (("fresh", fresh), ("pooled", pooled)):
        print(f"{name:>6}: median {statistics.median(times) * 1e3:8.1f} ms/request"
              f"  (min {min(times) * 1e3:.1f}, max {max(times) * 1e3:.1f})")
    delta = statistics.median(fresh) - statistics.median(pooled)
    print(f"delta:  {delta * 1e3:.1f} ms/request"
          f" ({100 * delta / statistics.median(fresh):.1f}% of fresh median)")
    print(f"pool: {pool.hits} hits / {pool.misses} misses,"
          f" {pool.retained_bytes / 2**20:.0f} MiB retained in freelists")


if __name__ == "__main__":
    main()
