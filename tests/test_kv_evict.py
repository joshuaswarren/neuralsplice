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

    def test_touch_overwrite_filters_stale(self) -> None:
        heap = EvictionHeap()
        heap.touch(1, 10)
        heap.touch(2, 20)
        heap.touch(1, 30)  # stale (1, 10) must be filtered at pop time
        self.assertEqual(heap.peek_oldest(), (2, 20))
        self.assertEqual(heap.pop_oldest(), (2, 20))
        self.assertEqual(heap.pop_oldest(), (1, 30))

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
        for step in range(4000):
            if live and rng.random() < 0.4:
                self.assertEqual(heap.pop_oldest(), naive.pop_oldest())
                live -= 1
            elif live and rng.random() < 0.2:
                key = rng.randrange(300)
                heap.forget(key)
                naive.forget(key)
                if key in heap._latest_tick or key in naive.ticks:
                    live -= 1
            else:
                key = rng.randrange(300)
                heap.touch(key, step)
                naive.touch(key, step)
                if key not in heap._latest_tick or heap._latest_tick[key] == step:
                    live += 1
            self.assertEqual(len(heap), len(naive))
        while live:
            self.assertEqual(heap.pop_oldest(), naive.pop_oldest())
            live -= 1
        self.assertIsNone(heap.pop_oldest())


if __name__ == "__main__":
    unittest.main()
