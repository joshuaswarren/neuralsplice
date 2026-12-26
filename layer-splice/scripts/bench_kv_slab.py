#!/usr/bin/env python3
"""Matched ABBA for KV block-run allocation: naive first-fit scan vs the
free-list slab under a seeded serving workload.

The baseline arm is the shape the naive allocator uses: keep a list of free
runs, scan it first-fit on every alloc, and rebuild-merge the whole list on
every free. The candidate is layersplice.kv_slab.KVSlab (bucketed free list,
O(1) neighbor lookup and bucket unlink, O(B) key shifts when a size bucket
appears or disappears). Both arms run the same seeded workload generator.
First-fit and best-fit can admit different requests, so the resulting
operation traces need not be identical. Both check block conservation and
coalescing every 512 operations and at the end.

The workload mirrors admission churn: many small block runs (prefill and
decode leases), a steady release stream, and periodic large batch slots.
"""
from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import layersplice.kv_slab as ks  # noqa: E402


class NaiveSlab:
    """First-fit scan over a free-run list; full merge pass on every free."""

    def __init__(self, n_blocks: int):
        self.n_blocks = n_blocks
        self.free = [(0, n_blocks)]
        self.live: dict[int, int] = {}

    def alloc(self, length: int) -> int:
        for i, (start, run_len) in enumerate(self.free):
            if run_len >= length:
                self.free.pop(i)
                if run_len > length:
                    self.free.insert(i, (start + length, run_len - length))
                for block in range(start, start + length):
                    self.live[block] = length
                return start
        raise ks.SlabExhausted("no fit")

    def free_run(self, start: int, length: int) -> None:
        for block in range(start, start + length):
            del self.live[block]
        runs = sorted(self.free + [(start, length)])
        merged = []
        for run_start, run_len in runs:
            if merged and merged[-1][0] + merged[-1][1] == run_start:
                merged[-1] = (merged[-1][0], merged[-1][1] + run_len)
            else:
                merged.append((run_start, run_len))
        self.free = merged

    def invariants(self) -> None:
        assert len(self.live) + sum(r[1] for r in self.free) == self.n_blocks
        runs = sorted(self.free)
        for (s1, l1), (s2, _) in zip(runs, runs[1:]):
            assert s1 + l1 < s2, "adjacent free runs must be merged"


def invariants(slab: ks.KVSlab) -> None:
    assert slab.live_blocks_consistent()
    runs = sorted(slab.free_runs())
    for (s1, l1), (s2, _) in zip(runs, runs[1:]):
        assert s1 + l1 < s2, "adjacent free runs must be merged"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--blocks", type=int, default=4096)
    parser.add_argument("--ops", type=int, default=20000)
    args = parser.parse_args(argv)

    def workload(rng: random.Random, allocator, is_slab: bool):
        live = []
        exhausted = 0
        for step in range(args.ops):
            roll = rng.random()
            if live and roll < 0.5:
                lease = live.pop(rng.randrange(len(live)))
                if is_slab:
                    lease.release()
                else:
                    start, length = lease
                    allocator.free_run(start, length)
            else:
                big = roll > 0.9
                want = rng.randint(48, 128) if big else rng.randint(1, 16)
                try:
                    if is_slab:
                        live.append(allocator.alloc(want))
                    else:
                        start = allocator.alloc(want)
                        live.append((start, want))
                except ks.SlabExhausted:
                    exhausted += 1
            if step % 512 == 0:
                invariants(allocator) if is_slab else allocator.invariants()
        for lease in live:
            if is_slab:
                lease.release()
            else:
                allocator.free_run(lease[0], lease[1])
        invariants(allocator) if is_slab else allocator.invariants()
        return exhausted

    def time_arm(is_slab: bool, seed: int) -> float:
        rng = random.Random(seed)
        allocator = ks.KVSlab(args.blocks) if is_slab else NaiveSlab(args.blocks)
        start = time.perf_counter()
        workload(rng, allocator, is_slab)
        return time.perf_counter() - start

    old, new, speedups = [], [], []
    for round_index in range(args.rounds):
        seed = 1000 + round_index
        a1 = time_arm(False, seed)
        b1 = time_arm(True, seed)
        b2 = time_arm(True, seed)
        a2 = time_arm(False, seed)
        old.extend((a1, a2))
        new.extend((b1, b2))
        speedups.append((a1 + a2) / (b1 + b2))

    print(f"{args.ops} ops over {args.blocks} blocks; naive first-fit scan "
          f"{1000 * statistics.median(old):.2f} ms; free-list slab "
          f"{1000 * statistics.median(new):.2f} ms; "
          f"{statistics.median(speedups):.2f}x matched median "
          f"({args.rounds} ABBA blocks); same workload generator + invariants on both arms",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
