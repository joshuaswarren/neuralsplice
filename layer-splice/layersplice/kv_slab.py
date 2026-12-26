#!/usr/bin/env python3
"""KV-cache slab allocator: O(1) amortized block-run leases over a free list
with neighbor coalescing.

Serving engines here allocate KV block runs on every admission and every
decode step (vllm_backend's block table is a static arange today; emmy stages
own whole buffers). As request churn grows, the naive shape - keep a list of
free runs, scan it first-fit on every alloc, rebuild it on every free - is
O(runs) per operation and dominates the admission path at thousands of
blocks.

The slab keeps three maps instead:

- ``_free_by_len``: run length -> deque of run starts, so an exact-length
  alloc is a popleft and a larger request splits the smallest sufficient run
  (best-fit bucket);
- ``_free_by_start`` / ``_free_by_end``: run starts and ends, so freeing a
  run finds both neighbors in O(1) and coalesces immediately - the allocator
  stays defragmented without ever scanning.

Every operation is O(1) amortized (alloc may split one run; free merges at
most two neighbors). Refusals are named: alloc past capacity raises
``SlabExhausted``, freeing an unknown or live run raises ``SlabError``.
scripts/bench_kv_slab.py races this against the naive scan under a seeded
mixed alloc/free workload with identical invariants checked on both sides.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import deque


class SlabError(ValueError):
    """A malformed slab operation (double free, bad release, wrong owner)."""


class SlabExhausted(MemoryError):
    """No free run can satisfy the request."""


class Lease:
    """A live block run. ``release()`` returns it to the slab exactly once."""

    __slots__ = ("length", "start", "_released", "_slab")

    def __init__(self, start: int, length: int, slab: KVSlab):
        self.start = start
        self.length = length
        self._slab = slab
        self._released = False

    @property
    def blocks(self) -> range:
        return range(self.start, self.start + self.length)

    def release(self) -> None:
        if self._released:
            raise SlabError(f"lease [{self.start}, +{self.length}) released twice")
        self._released = True
        self._slab._free_run(self.start, self.length)


class KVSlab:
    """A slab of ``n_blocks`` KV blocks leased as contiguous runs."""

    def __init__(self, n_blocks: int):
        if not isinstance(n_blocks, int) or n_blocks < 1:
            raise ValueError("n_blocks must be a positive whole number")
        self.n_blocks = n_blocks
        self._free_by_len: dict[int, deque[int]] = {n_blocks: deque([0])}
        self._free_by_start = {0: n_blocks}
        self._free_by_end = {n_blocks: 0}
        self.live_runs: dict[int, int] = {}
        self._lens_sorted: list[int] | None = None  # lazy index over bucket keys

    def alloc(self, length: int) -> Lease:
        """Lease ``length`` contiguous blocks, splitting one free run."""
        if not isinstance(length, int) or length < 1:
            raise ValueError("length must be a positive whole number")
        bucket = self._free_by_len.get(length)
        if bucket:
            start = bucket.popleft()
            if not bucket:
                del self._free_by_len[length]
            self._drop_maps(start, length)
            self._take_run(start, length)
            return Lease(start, length, self)

        # best fit: the smallest free run that is strictly larger
        best_len = self._smallest_sufficient(length)
        if best_len is None:
            raise SlabExhausted(
                f"no free run of {length} blocks (largest free run "
                f"{max(self._free_by_len, default=0)})")
        bucket = self._free_by_len[best_len]
        start = bucket.popleft()
        if not bucket:
            del self._free_by_len[best_len]
        self._drop_maps(start, best_len)
        tail_start, tail_len = start + length, best_len - length
        self._insert_run(tail_start, tail_len)
        self._take_run(start, length)
        return Lease(start, length, self)

    # -- internals ---------------------------------------------------------

    def _smallest_sufficient(self, length: int) -> int | None:
        """Smallest bucket key > length, via a lazily sorted key index."""
        if self._lens_sorted is None:
            self._lens_sorted = sorted(self._free_by_len)
        index = bisect_right(self._lens_sorted, length)
        return self._lens_sorted[index] if index < len(self._lens_sorted) else None

    def _drop_maps(self, start: int, length: int) -> None:
        """Forget a run in the start/end maps; bucket bookkeeping is the
        caller's (alloc pops, free inserts)."""
        del self._free_by_start[start]
        del self._free_by_end[start + length]
        self._lens_sorted = None  # a bucket may have emptied

    def _remove_run(self, start: int, length: int) -> None:
        self._drop_maps(start, length)
        bucket = self._free_by_len[length]
        bucket.remove(start)
        if not bucket:
            del self._free_by_len[length]

    def _insert_run(self, start: int, length: int) -> None:
        if length not in self._free_by_len:
            self._free_by_len[length] = deque([start])
            if self._lens_sorted is not None:
                self._lens_sorted.insert(bisect_right(self._lens_sorted, length), length)
        else:
            self._free_by_len[length].append(start)
        self._free_by_start[start] = length
        self._free_by_end[start + length] = start

    def _take_run(self, start: int, length: int) -> None:
        """Record the lease. Runs come off the disjoint free maps, so overlap
        is impossible by construction; the live map is for release validation."""
        if start in self.live_runs:
            raise SlabError(f"block {start} allocated twice")
        self.live_runs[start] = length

    def _free_run(self, start: int, length: int) -> None:
        if self.live_runs.get(start) != length:
            raise SlabError(f"run [{start}, +{length}) is not the live lease being freed")
        del self.live_runs[start]
        # coalesce with the left and right free neighbors in O(1)
        left_start = self._free_by_end.get(start)            # end -> neighbor start
        right_len = self._free_by_start.get(start + length)  # start -> neighbor length
        if left_start is not None:
            self._remove_run(left_start, start - left_start)
            length += start - left_start
            start = left_start
        if right_len is not None:
            self._remove_run(start + length, right_len)
            length += right_len
        self._insert_run(start, length)

    # -- introspection -----------------------------------------------------

    def free_blocks(self) -> int:
        return sum(n * len(runs) for n, runs in self._free_by_len.items())

    def live_blocks_consistent(self) -> bool:
        return len(self.live) + self.free_blocks() == self.n_blocks

    def free_runs(self) -> list[tuple[int, int]]:
        return sorted(self._free_by_start.items())

    def live_blocks_consistent(self) -> bool:
        return sum(self.live_runs.values()) + self.free_blocks() == self.n_blocks
