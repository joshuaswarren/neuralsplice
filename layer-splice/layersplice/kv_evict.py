"""Standalone LRU index for keys that a KV owner has marked evictable.

This index does not own KV memory or decide which blocks are safe to
evict. Callers must enforce the pool's ownership and pinning rules. No
serving path currently uses this index.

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


class EvictionHeap:
    """Indexed min-heap ordered by ``(last_use_tick, key)``.

    Each live key has exactly one slot. Peek is O(1); insertion, updates
    in either direction, and removal are O(log n); space is O(n).
    """

    __slots__ = ("_heap", "_index")

    def __init__(self) -> None:
        self._heap: list[tuple[int, int]] = []
        self._index: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self._heap)

    def _swap(self, i: int, j: int) -> None:
        heap = self._heap
        heap[i], heap[j] = heap[j], heap[i]
        self._index[heap[i][1]] = i
        self._index[heap[j][1]] = j

    def _sift_up(self, i: int) -> None:
        heap = self._heap
        while i > 0:
            parent = (i - 1) // 2
            if heap[parent] <= heap[i]:
                break
            self._swap(i, parent)
            i = parent

    def _sift_down(self, i: int) -> None:
        heap = self._heap
        child = 2 * i + 1
        while child < len(heap):
            right = child + 1
            if right < len(heap) and heap[right] < heap[child]:
                child = right
            if heap[i] <= heap[child]:
                break
            self._swap(i, child)
            i, child = child, 2 * child + 1

    def touch(self, key: int, tick: int) -> None:
        """Insert or overwrite a key; ticks need not increase."""
        heap = self._heap
        i = self._index.get(key)
        if i is None:
            self._index[key] = len(heap)
            heap.append((tick, key))
            self._sift_up(len(heap) - 1)
            return

        old_tick = heap[i][0]
        if tick != old_tick:
            heap[i] = (tick, key)
            if tick < old_tick:
                self._sift_up(i)
            else:
                self._sift_down(i)

    def _remove_at(self, i: int) -> tuple[int, int]:
        heap = self._heap
        tick, key = heap[i]
        last = heap.pop()
        del self._index[key]
        if i < len(heap):
            heap[i] = last
            self._index[last[1]] = i
            if i > 0 and last < heap[(i - 1) // 2]:
                self._sift_up(i)
            else:
                self._sift_down(i)
        return key, tick

    def forget(self, key: int) -> bool:
        """Remove ``key`` immediately; return whether it was present."""
        i = self._index.get(key)
        if i is None:
            return False
        self._remove_at(i)
        return True

    def peek_oldest(self) -> tuple[int, int] | None:
        """Oldest ``(key, tick)`` without removing it, or ``None``."""
        if not self._heap:
            return None
        tick, key = self._heap[0]
        return key, tick

    def pop_oldest(self) -> tuple[int, int] | None:
        """Remove the smallest tick, breaking ties toward the smaller key."""
        if not self._heap:
            return None
        return self._remove_at(0)
