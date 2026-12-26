"""Parity and mechanics tests for layersplice.kv_evict."""

from __future__ import annotations

import os
import sys
import unittest
from random import Random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "layer-splice"))

from layersplice.kv_evict import EvictionHeap  # noqa: E402


class NaiveEvictor:
    """Reference arm: linear-scan smallest-(tick, key) selection."""

    def __init__(self) -> None:
        self.ticks: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self.ticks)

    def touch(self, key: int, tick: int) -> None:
        self.ticks[key] = tick

    def forget(self, key: int) -> bool:
        return self.ticks.pop(key, None) is not None

    def pop_oldest(self):
        if not self.ticks:
            return None
        key = min(self.ticks, key=lambda k: (self.ticks[k], k))
        return key, self.ticks.pop(key)

    def peek_oldest(self):
        if not self.ticks:
            return None
        key = min(self.ticks, key=lambda k: (self.ticks[k], k))
        return key, self.ticks[key]


class TestKvEvict(unittest.TestCase):
    def test_order_and_tie_break(self) -> None:
        heap = EvictionHeap()
        heap.touch(7, 100)
        heap.touch(3, 100)
        heap.touch(9, 50)
        self.assertEqual(heap.pop_oldest(), (9, 50))
        self.assertEqual(heap.pop_oldest(), (3, 100))
        self.assertEqual(heap.pop_oldest(), (7, 100))
        self.assertIsNone(heap.pop_oldest())

    def test_touch_reorders_in_both_directions(self) -> None:
        heap = EvictionHeap()
        heap.touch(1, 10)
        heap.touch(2, 20)
        heap.touch(1, 30)
        self.assertEqual(heap.peek_oldest(), (2, 20))
        heap.touch(1, -5)
        self.assertEqual(heap.peek_oldest(), (1, -5))
        self.assertEqual(heap.pop_oldest(), (1, -5))
        self.assertEqual(heap.pop_oldest(), (2, 20))
        self.assertIsNone(heap.pop_oldest())

    def test_forget_and_readd_do_not_leave_duplicate_slots(self) -> None:
        heap = EvictionHeap()
        heap.touch(1, 10)
        heap.touch(2, 20)
        for tick in (10, 30, 10, -5, 20):
            self.assertTrue(heap.forget(1))
            self.assertEqual(heap._heap, [(20, 2)])
            heap.touch(1, tick)
            heap.touch(1, tick)
            self.assertEqual(len(heap._heap), 2)
        self.assertEqual(heap.pop_oldest(), (1, 20))
        self.assertEqual(heap.pop_oldest(), (2, 20))
        self.assertEqual(heap._index, {})
        self.assertIsNone(heap.pop_oldest())

    def test_forget(self) -> None:
        heap = EvictionHeap()
        heap.touch(5, 1)
        self.assertTrue(heap.forget(5))
        self.assertFalse(heap.forget(5))
        self.assertIsNone(heap.pop_oldest())

    def test_peek_is_non_destructive(self) -> None:
        heap = EvictionHeap()
        heap.touch(4, 2)
        self.assertEqual(heap.peek_oldest(), (4, 2))
        self.assertEqual(heap.peek_oldest(), (4, 2))
        self.assertEqual(len(heap), 1)
        self.assertEqual(heap.pop_oldest(), (4, 2))

    def test_random_parity_with_naive_scan(self) -> None:
        rng = Random(20261226)
        heap = EvictionHeap()
        naive = NaiveEvictor()
        live = 0
        for _ in range(4000):
            action = rng.random()
            if live and action < 0.2:
                self.assertEqual(heap.pop_oldest(), naive.pop_oldest())
                live -= 1
            elif live and action < 0.4:
                key = rng.randrange(40)
                removed = naive.forget(key)
                self.assertEqual(heap.forget(key), removed)
                if removed:
                    live -= 1
            else:
                key = rng.randrange(40)
                tick = rng.randrange(-50, 51)
                if key not in naive.ticks:
                    live += 1
                heap.touch(key, tick)
                naive.touch(key, tick)
            self.assertEqual(len(naive), live)
            self.assertEqual(len(heap), live)
            self.assertEqual(heap.peek_oldest(), naive.peek_oldest())
            self.assertEqual(len(heap._index), live)
            for i, entry in enumerate(heap._heap):
                tick, key = entry
                self.assertEqual(heap._index[key], i)
                self.assertEqual(naive.ticks[key], tick)
                if i:
                    self.assertLessEqual(heap._heap[(i - 1) // 2], entry)
        for _ in range(live):
            expected = naive.pop_oldest()
            self.assertIsNotNone(expected)
            self.assertEqual(heap.pop_oldest(), expected)
        self.assertIsNone(heap.pop_oldest())
        self.assertIsNone(naive.pop_oldest())


if __name__ == "__main__":
    unittest.main()
