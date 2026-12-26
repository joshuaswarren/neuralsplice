"""Matched ABBA benchmark: linear-scan eviction vs eviction heap.

Both arms run the identical seeded workload (touch / forget / evict
interleaves at serving-realistic ratios) and must produce the same
eviction key sequence -- the sequence is checked after every block
before any timing is recorded.
"""

from __future__ import annotations

import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tests"))
from layersplice.kv_evict import EvictionHeap
from test_kv_evict import NaiveEvictor


def run_workload(evictor, rng, n_blocks, n_steps, live_target) -> list[int]:
    """Drive one workload; return the eviction key sequence."""
    evicted: list[int] = []
    for step in range(n_steps):
        key = rng.randrange(n_blocks)
        evictor.touch(key, step)
        if len(evictor) > live_target:
            out = evictor.pop_oldest()
            assert out is not None
            evicted.append(out[0])
        if rng.random() < 0.05:
            evictor.forget(rng.randrange(n_blocks))
    while len(evictor):
        out = evictor.pop_oldest()
        assert out is not None
        evicted.append(out[0])
    return evicted


def block(label: str, n_blocks, n_steps, live_target) -> float:
    """Run the ABBA block; report per-arm raw times, then the ratio.

    Every arm's time is printed as measured -- no min()/slot games --
    and the returned ratio uses the *median* of each arm's two runs so
    one noise spike cannot fake a win.  Sequence equality is asserted
    before any ratio is reported.
    """
    times: dict[str, list[float]] = {"NaiveEvictor": [], "EvictionHeap": []}
    first_seq = None
    for arm in range(2):  # ABBA ordering: naive/heap then heap/naive
        order = (NaiveEvictor, EvictionHeap) if arm == 0 else (EvictionHeap, NaiveEvictor)
        for cls in order:
            rng = random.Random(4242)
            t0 = time.perf_counter()
            seq = run_workload(cls(), rng, n_blocks, n_steps, live_target)
            dt = time.perf_counter() - t0
            times[cls.__name__].append(dt)
            print(f"  arm {cls.__name__}: {dt * 1e3:.2f}ms "
                  f"({n_steps} steps, {len(seq)} evictions)", flush=True)
            if first_seq is None:
                first_seq = seq
            assert seq == first_seq, "eviction sequences diverged between arms"
    naive = statistics.median(times["NaiveEvictor"])
    heap = statistics.median(times["EvictionHeap"])
    ratio = naive / heap
    print(
        f"{label}: naive={naive * 1e3:.2f}ms heap={heap * 1e3:.2f}ms "
        f"speedup={ratio:.2f}x seq_match=True"
    )
    return ratio


def main() -> None:
    ratios = [
        block("blocks=2000 steps=20000 live=800", 2000, 20000, 800),
        block("blocks=20000 steps=60000 live=8000", 20000, 60000, 8000),
        block("blocks=20000 steps=60000 live=15000", 20000, 60000, 15000),
    ]
    print(f"matched_median_speedup={statistics.median(ratios):.2f}x")


if __name__ == "__main__":
    main()
