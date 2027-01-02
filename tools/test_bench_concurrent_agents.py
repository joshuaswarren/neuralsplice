"""Negative-control tests for the concurrent shared-prefix benchmark receipt.

`bench_concurrent_agents.validate_receipt` is the only authority on whether a
committed receipt is a real measurement: it must reject a receipt that omits a
slot count or that records a zero prefix-cache hit rate in shared mode (a
"shared prefix" run where the cache never hit is not a shared-prefix run).
"""

import unittest

import bench_concurrent_agents as bench

SLOTS = (1, 4, 8, 16)


def _cell(slot_count, mode, hit_rate):
    return {
        "slot_count": slot_count,
        "mode": mode,
        "aggregate_tokens_per_s": 12.5,
        "p95_ttft_ms": 80.0,
        "prefix_cache_hit_rate": hit_rate,
        "peak_gpu_temperature_c": 61.0,
        "peak_gpu_power_w": 220.0,
        "outputs": ["ok"] * slot_count,
    }


def _receipt(slot_counts=SLOTS, shared_rate=0.9, unshared_rate=0.0, parity=True):
    cells = {}
    for n in slot_counts:
        cells[f"{n}:shared"] = _cell(n, "shared", shared_rate)
        cells[f"{n}:unshared"] = _cell(n, "unshared", unshared_rate)
    return {
        "schema": bench.SCHEMA,
        "cells": cells,
        "greedy_parity": {"identical": parity, "per_tail": []},
    }


class ValidateReceiptTest(unittest.TestCase):
    def test_valid_receipt_passes(self):
        self.assertEqual(bench.validate_receipt(_receipt()), [])

    def test_missing_slot_count_is_rejected(self):
        problems = bench.validate_receipt(_receipt(slot_counts=(1, 4, 8)))
        self.assertTrue(any("missing cell" in p and "16" in p for p in problems))
        self.assertTrue(any("shared" in p for p in problems))

    def test_zero_shared_hit_rate_is_rejected(self):
        problems = bench.validate_receipt(_receipt(shared_rate=0.0))
        self.assertTrue(any("hit rate is zero" in p for p in problems))
        self.assertTrue(any(":shared" in p for p in problems))

    def test_unshared_zero_hit_rate_is_allowed(self):
        # The unshared arm SHOULD be a cold prefill: zero hits are correct there.
        self.assertEqual(bench.validate_receipt(_receipt(unshared_rate=0.0)), [])

    def test_missing_cell_metric_is_rejected(self):
        receipt = _receipt(slot_counts=(1, 4, 8, 16))
        del receipt["cells"]["8:shared"]["aggregate_tokens_per_s"]
        problems = bench.validate_receipt(receipt)
        self.assertTrue(any("missing aggregate_tokens_per_s" in p for p in problems))

    def test_greedy_parity_mismatch_is_rejected(self):
        problems = bench.validate_receipt(_receipt(parity=False))
        self.assertTrue(any("token-identical" in p for p in problems))


class PromptDrugTest(unittest.TestCase):
    def test_prompts_share_prefix_and_differ_in_tail(self):
        a = bench.build_prompt_text(1, 0)
        b = bench.build_prompt_text(1, 1)
        self.assertNotEqual(a, b)
        # the shared prefix is a leading substring; only the agent tail differs
        common = 0
        for ca, cb in zip(a, b):
            if ca != cb:
                break
            common += 1
        self.assertGreater(common, len(a) // 2)

    def test_slot_counts_parse(self):
        self.assertEqual(bench.argparse_slots("1,4,8,16"), (1, 4, 8, 16))


if __name__ == "__main__":
    unittest.main()