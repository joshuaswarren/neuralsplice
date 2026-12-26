#!/usr/bin/env python3
"""Request-queue batch coalescer: O(1) submit, indexed bucket selection.

Every decode step, the serving loop must pick the requests that go into the
next micro-batch. The naive shape keeps one flat arrival list and re-scans it
on every tick to find the entries that belong together - O(queue) per step,
paid even when only a handful of requests are admitted. This module keeps a
per-key bucket (arrival key = the compatibility class the scheduler batches
by) plus a monotonically increasing sequence, so:

- ``submit`` is one append and one index write;
- ``drain`` sorts active bucket keys, chooses the largest group (ties go to
  the lowest key), then pops up to ``max_batch`` entries in arrival order.
  For B active buckets, this is O(B log B + popped), without scanning queued
  requests individually;
- per-key FIFO is exact (buckets are FIFOs and keys never reorder inside a
  bucket), and ``pending()`` is O(1).

scripts/bench_queue_coalesce.py races this against the flat-list baseline
under a seeded arrival/drain workload. Both arms implement the same
bucket-selection rule; the benchmark checks exact parity of every batch,
with no loss or duplication, before reporting the results.
"""
from __future__ import annotations

from collections import deque


class Coalescer:
    """Indexed arrival queue grouped by batch-compatibility key."""

    def __init__(self):
        self._buckets: dict[bytes, deque] = {}
        self._seq: dict[bytes, int] = {}
        self._pending = 0

    def submit(self, key: bytes, item) -> None:
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = self._buckets[key] = deque()
            self._seq[key] = 0
        bucket.append((self._seq[key], item))
        self._seq[key] += 1
        self._pending += 1

    def drain(self, max_batch: int):
        """Pop the chosen bucket in arrival order; nonpositive limits are no-ops."""
        if max_batch <= 0 or self._pending == 0:
            return []
        best_key = None
        best_len = -1
        for key in sorted(self._buckets):        # ties -> lowest key
            bucket = self._buckets[key]
            if len(bucket) > best_len:
                best_len = len(bucket)
                best_key = key
        bucket = self._buckets[best_key]
        take = min(max_batch, len(bucket))
        drained = []
        for _ in range(take):
            _, item = bucket.popleft()
            drained.append(item)
        self._pending -= take
        if not bucket:
            del self._buckets[best_key]
        return drained

    def pending(self) -> int:
        return self._pending

    def pending_keys(self) -> int:
        return len(self._buckets)


class FlatQueue:
    """The naive baseline: one flat list, full scan on every drain."""

    def __init__(self):
        self._items: list[tuple[bytes, int, object]] = []
        self._seq: dict[bytes, int] = {}
        self._arrived = 0

    def submit(self, key: bytes, item) -> None:
        self._seq[key] = self._seq.get(key, 0)
        self._items.append((key, self._seq[key], item))
        self._seq[key] += 1
        self._arrived += 1

    def drain(self, max_batch: int):
        """Select and drain the same bucket via a flat scan. Nonpositive limits are no-ops."""
        if max_batch <= 0 or not self._items:
            return []
        counts: dict[bytes, int] = {}
        for key, _, _ in self._items:
            counts[key] = counts.get(key, 0) + 1
        best_key = None
        best_len = -1
        for key in sorted(counts):
            if counts[key] > best_len:
                best_len = counts[key]
                best_key = key
        drained = []
        remaining = []
        for entry in self._items:
            if entry[0] == best_key and len(drained) < max_batch:
                drained.append(entry[2])
            else:
                remaining.append(entry)
        self._items = remaining
        return drained

    def pending(self) -> int:
        return len(self._items)

    def pending_keys(self) -> int:
        return len({key for key, _, _ in self._items})
