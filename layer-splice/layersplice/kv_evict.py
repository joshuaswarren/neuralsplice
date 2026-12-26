"""Free-slot eviction planner for shared KV block pools.

A prefix-sharing KV pool hands out fixed-size blocks.  Blocks held by
finished requests return to the free pool, but blocks still referenced by
live requests may be evicted (and recomputed) once the pool runs dry and
no free block satisfies an allocation.  Deciding *which* referenced block
to sacrifice is the eviction policy; the two classic answers are

* a linear scan over every referenced block, picking the one whose
  ``last_use`` tick is smallest -- correct, and O(n) per eviction, and
* a min-heap keyed on ``last_use`` -- also correct, and O(log n) per
  pop, which is what a decode loop that evicts every few steps wants.

``EvictionHeap`` implements the heap side.  The API is deliberately
mechanical so a backend can drive it from its radix-cache lock-eviction
path without importing anything heavy:

``touch(key, tick)``
    Record (or overwrite) a block's last-use tick.
``pop_oldest()``
    Remove and return ``(key, tick)`` for the block with the smallest
    tick, or ``None`` when the heap is empty.
``forget(key)``
    Drop a key without popping (block became free by other means).
``__len__`` / ``peek_oldest()``
    Size and non-destructive oldest inspection.

``NaiveEvictor`` in ``bench_kv_evict.py`` is the reference arm: the same
policy (smallest tick wins, ties broken by key) implemented with a
linear scan, used both as the correctness oracle and as the baseline in
the matched ABBA benchmark.
"""

from __future__ import annotations

import heapq


class EvictionHeap:
    """Min-heap of ``(last_use_tick, key)`` with lazy invalidation.

    The heap invariant gives the oldest block at the root in O(1); pops
    and touches cost O(log n).  Overwritten keys leave stale entries in
    the heap, filtered at pop time by ``latest_tick`` -- the classic
    lazy-delete pattern.  Stale depth is bounded by the number of
    touches, not by the live key count, and every stale entry is popped
    exactly once, so total work across a workload is O(T log T).
    """

    __slots__ = ("_heap", "_latest_tick", "_pending")

    def __init__(self) -> None:
        self._heap: list[tuple[int, int]] = []
        self._latest_tick: dict[int, int] = {}
        # Keys already represented somewhere in ``_heap``.  A touch of an
        # already-pending key only updates ``_latest_tick``; the heap
        # entry for its *insertion* tick stays until a pop filters it,
        # and the fresh tick is picked up then via a re-push.
        self._pending: set[int] = set()

    def __len__(self) -> int:
        """Number of live keys."""
        return len(self._latest_tick)

    def touch(self, key: int, tick: int) -> None:
        """Record ``key`` last used at ``tick`` (overwriting any prior)."""
        self._latest_tick[key] = tick
        if key not in self._pending:
            heapq.heappush(self._heap, (tick, key))
            self._pending.add(key)

    def forget(self, key: int) -> bool:
        """Drop ``key`` outright; ``True`` when it was live."""
        if self._latest_tick.pop(key, None) is None:
            return False
        self._pending.discard(key)
        return True

    def peek_oldest(self) -> tuple[int, int] | None:
        """Oldest ``(key, tick)`` without removing it, or ``None``."""
        while self._heap:
            tick, key = self._heap[0]
            if self._latest_tick.get(key) == tick:
                return key, tick
            self._pending.discard(key)
            heapq.heappop(self._heap)
            fresh = self._latest_tick.get(key)
            if fresh is not None:
                # The key was re-touched while this entry sat in the
                # heap; its newer tick must enter the heap now, or it
                # would be invisible until some unrelated pop.
                heapq.heappush(self._heap, (fresh, key))
                self._pending.add(key)
        return None

    def pop_oldest(self) -> tuple[int, int] | None:
        """Remove and return the oldest ``(key, tick)``, or ``None``.

        Ties on ``tick`` break toward the smaller key (heap order),
        matching the naive scan's ``min`` over ``(tick, key)`` tuples.
        """
        while self._heap:
            tick, key = heapq.heappop(self._heap)
            self._pending.discard(key)
            if self._latest_tick.get(key) == tick:
                del self._latest_tick[key]
                return key, tick
            fresh = self._latest_tick.get(key)
            if fresh is not None:
                heapq.heappush(self._heap, (fresh, key))
                self._pending.add(key)
        return None
