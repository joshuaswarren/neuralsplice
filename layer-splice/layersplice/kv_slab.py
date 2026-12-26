#!/usr/bin/env python3
"""KV-cache slab allocator with FIFO size buckets and neighbor coalescing.

Serving engines here allocate KV block runs on every admission and every
decode step (vllm_backend's block table is a static arange today; emmy stages
own whole buffers). As request churn grows, the naive shape - keep a list of
free runs, scan it first-fit on every alloc, rebuild it on every free - is
O(runs) per operation and dominates the admission path at thousands of
blocks.

The slab keeps three maps instead:

- ``_free_by_len``: run length -> insertion-ordered dictionary of starts.
  Pop the oldest run or unlink a known run in expected O(1).
- ``_free_by_start`` / ``_free_by_end``: locate the two free neighbors for
  a release in expected O(1), without scanning live or free runs.

Best fit searches the sorted length keys in O(log B) for B size buckets.
Creating or retiring a bucket shifts O(B) keys; updating a nonempty bucket
does not touch the size index. Allocation may split one run and release
may merge at most two neighbors. ``SlabExhausted`` means no run fits;
``SlabError`` means an invalid release. The benchmark compares a seeded
allocation/release workload with a first-fit scan.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right, insort
from collections import OrderedDict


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
        if isinstance(n_blocks, bool) or not isinstance(n_blocks, int) or n_blocks < 1:
            raise ValueError("n_blocks must be a positive whole number")
        self.n_blocks = n_blocks
        self._free_by_len: dict[int, OrderedDict[int, None]] = {n_blocks: OrderedDict([(0, None)])}
        self._free_by_start = {0: n_blocks}
        self._free_by_end = {n_blocks: 0}
        self.live_runs: dict[int, int] = {}
        self._lens_sorted = [n_blocks]

    def alloc(self, length: int) -> Lease:
        """Lease ``length`` contiguous blocks, splitting one free run."""
        if isinstance(length, bool) or not isinstance(length, int) or length < 1:
            raise ValueError("length must be a positive whole number")
        best_len = length if length in self._free_by_len else self._smallest_sufficient(length)
        if best_len is None:
            largest = self._lens_sorted[-1] if self._lens_sorted else 0
            raise SlabExhausted(f"no free run of {length} blocks (largest free run {largest})")

        bucket = self._free_by_len[best_len]
        start, _ = bucket.popitem(last=False)
        if not bucket:
            self._remove_bucket(best_len)
        self._drop_maps(start, best_len)
        if best_len > length:
            self._insert_run(start + length, best_len - length)
        self._take_run(start, length)
        return Lease(start, length, self)

    # -- internals ---------------------------------------------------------

    def _smallest_sufficient(self, length: int) -> int | None:
        """Smallest bucket key > length in the maintained size index."""
        index = bisect_right(self._lens_sorted, length)
        return self._lens_sorted[index] if index < len(self._lens_sorted) else None

    def _drop_maps(self, start: int, length: int) -> None:
        """Forget a run in the start/end maps; bucket bookkeeping is the
        caller's (alloc pops, free inserts)."""
        del self._free_by_start[start]
        del self._free_by_end[start + length]

    def _remove_bucket(self, length: int) -> None:
        del self._free_by_len[length]
        self._lens_sorted.pop(bisect_left(self._lens_sorted, length))

    def _remove_run(self, start: int, length: int) -> None:
        self._drop_maps(start, length)
        bucket = self._free_by_len[length]
        del bucket[start]
        if not bucket:
            self._remove_bucket(length)

    def _insert_run(self, start: int, length: int) -> None:
        bucket = self._free_by_len.get(length)
        if bucket is None:
            bucket = self._free_by_len[length] = OrderedDict()
            insort(self._lens_sorted, length)
        bucket[start] = None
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
        # Locate the left and right free neighbors without scanning.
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

    def free_runs(self) -> list[tuple[int, int]]:
        return sorted(self._free_by_start.items())

    def live_blocks_consistent(self) -> bool:
        return sum(self.live_runs.values()) + self.free_blocks() == self.n_blocks
