# SPDX-License-Identifier: Apache-2.0
"""Tests for hybrid MLX ArraysCache O(1) snapshots and chunked prefill evals."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest import mock

from specfabric import adapters

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
import test_kv_checkpoint as kv_test  # noqa: E402


class _TrackedTensor:
    """Immutable GPU-tensor stand-in that counts if copy.deepcopy touches it."""

    def __init__(self, tag: str, counter: dict[str, int]):
        self.tag = tag
        self._counter = counter

    def __deepcopy__(self, memo):
        self._counter["deepcopies"] += 1
        return _TrackedTensor(self.tag, self._counter)


def _make_arrays_cache_class(counter: dict[str, int]):
    class ArraysCache:
        def __init__(self):
            self.cache = [None, None]
            self.left_padding = None
            self.lengths = None

        def is_trimmable(self) -> bool:
            return False

        @property
        def state(self):
            return self.cache

        def feed(self, toks):
            prev = self.cache[0].tag if self.cache[0] is not None else ""
            seq = ",".join(str(t) for t in toks)
            tag = f"{prev}|{seq}" if prev else seq
            self.cache[0] = _TrackedTensor(tag, counter)
            self.cache[1] = _TrackedTensor(f"ssm:{tag}", counter)

    return ArraysCache


class TestHybridMlxCacheOptimizations(unittest.TestCase):
    def test_arrays_cache_snapshot_and_restore_skip_tensor_deepcopy(self):
        counter = {"deepcopies": 0}
        ArraysCache = _make_arrays_cache_class(counter)
        c = ArraysCache()
        c.feed([1, 2, 3])
        orig_t0 = c.cache[0]

        ckpt = adapters._snapshot_caches([c], rows=4)
        self.assertEqual(counter["deepcopies"], 0)
        self.assertIsNot(ckpt[0], c)
        self.assertIsNot(ckpt[0].cache, c.cache)
        self.assertIs(ckpt[0].cache[0], orig_t0)

        # Speculative forward mutates live cache slots; checkpoint stays isolated.
        c.feed([9, 8, 7])
        self.assertNotEqual(c.cache[0].tag, orig_t0.tag)
        self.assertEqual(ckpt[0].cache[0].tag, "1,2,3")

        # First restore returns fresh container without deep-copying tensors.
        restored1 = adapters._restore_caches([c], ckpt, over=3)
        self.assertEqual(counter["deepcopies"], 0)
        self.assertIsNotNone(restored1)
        self.assertIsNot(restored1[0], ckpt[0])
        self.assertIsNot(restored1[0].cache, ckpt[0].cache)
        self.assertEqual(restored1[0].cache[0].tag, "1,2,3")

        # Mutating restored1 does NOT corrupt ckpt for a second restore.
        restored1[0].feed([99])
        restored2 = adapters._restore_caches(restored1, ckpt, over=1)
        self.assertEqual(counter["deepcopies"], 0)
        self.assertEqual(restored2[0].cache[0].tag, "1,2,3")

    def test_verify_and_draft_eval_caches_between_512_token_prefill_chunks(self):
        counter = {"deepcopies": 0}
        ArraysCache = _make_arrays_cache_class(counter)

        # Short prompt (<=512) must keep exact 1 eval in verify (zero extra evals).
        short_state = {"fed_rows": []}
        with mock.patch.dict(sys.modules, kv_test._fake_mx(short_state)):
            v_short = kv_test._make_verify([ArraysCache()], short_state)
            v_short.verify([1, 2, 3, 4], [9, 8])
            self.assertEqual(short_state["evals"], 1)
            self.assertEqual(counter["deepcopies"], 0)

        # Long prompt (gap = 1536 = 3 x 512 chunks) must materialize cache leaves
        # after each 512-token chunk instead of building one giant lazy graph.
        long_state = {"fed_rows": []}
        with mock.patch.dict(sys.modules, kv_test._fake_mx(long_state)):
            v_long = kv_test._make_verify([ArraysCache()], long_state)
            long_prompt = list(range(1, 1538))  # want = 1536 -> 3 chunks of 512
            v_long.verify(long_prompt, [9, 8])
            # 3 intermediate chunk cache evals + 1 final verify packet eval = 4.
            self.assertEqual(long_state["evals"], 4)
            self.assertEqual([len(r) for r in long_state["fed_rows"]], [512, 512, 512, 3])
            self.assertEqual(counter["deepcopies"], 0)

        # Draft _ensure also materializes caches across 512-token gap chunks.
        draft_state = {"fed_rows": []}
        with mock.patch.dict(sys.modules, kv_test._fake_mx(draft_state)):
            d_long = kv_test._make_draft([ArraysCache()], draft_state)
            d_long.propose(list(range(1, 1538)), depth=3, step_id=1)
            self.assertEqual(draft_state["evals"], 3)
            self.assertEqual(counter["deepcopies"], 0)


if __name__ == "__main__":
    unittest.main()
