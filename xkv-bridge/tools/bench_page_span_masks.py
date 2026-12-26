#!/usr/bin/env python3
"""Exact-base ABBA for XKV page planning and fresh-plan paged gathers.

Both arms use the same engine/gather code, tables, lengths, and KV bytes.
Only shared_page.plan_spans changes. No GPU, model, or network is timed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xkv import shared_page
from xkv.engines import shared_paged
from xkv.tensor import F16

BS, HEADS, DIM = 16, 8, 128


def load_base(path):
    spec = importlib.util.spec_from_file_location("xkv._compare_base_shared_page", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_tables(width, pages, layout, rng):
    if layout == "private":
        tables = [list(range(q * pages, (q + 1) * pages)) for q in range(width)]
    elif layout == "regroup":
        # Interleave cohorts as prefix relationships change and readers finish.
        tables = [[c * width + ((q + c // 8) % width) // 2 for c in range(pages)]
                  for q in range(width)]
    else:
        tail = 4
        prefix = rng.permutation(pages - tail).tolist()
        tables = [prefix + list(range(pages - tail + q * tail, pages + q * tail)) for q in range(width)]
    lengths = [max(0, (pages - q % 3) * BS - q % BS) for q in range(width)]
    return tables, lengths


def measure(fn, planner):
    # Swapping implementations and discarding outputs is outside the timed region.
    with patch.object(shared_page, "plan_spans", planner):
        start = time.perf_counter_ns()
        output = fn()
        ms = (time.perf_counter_ns() - start) / 1e6
    del output
    return ms


def abba(fn, old, new, rounds):
    measure(fn, old)
    measure(fn, new)
    samples = [[measure(fn, planner) for planner in (old, new, new, old)] for _ in range(rounds)]
    return {
        "ms_abba": samples,
        "base_median_ms": statistics.median(t for a, _, _, d in samples for t in (a, d)),
        "candidate_median_ms": statistics.median(t for _, b, c, _ in samples for t in (b, c)),
        "paired_speedup": statistics.median((a + d) / (b + c) for a, b, c, d in samples),
    }


def check_gather(kv, tables, lengths, old, new):
    def collect(planner):
        reader = shared_paged.SharedReader(kv)
        with patch.object(shared_page, "plan_spans", planner):
            pairs = shared_paged.batch_gather(kv, tables, lengths, F16, reader=reader)
        return pairs, reader.fetches

    a, a_fetch = collect(old)
    b, b_fetch = collect(new)
    if list(a_fetch.items()) != list(b_fetch.items()):
        raise AssertionError("physical fetch counts or first-fetch order changed")
    for old_pair, new_pair in zip(a, b, strict=True):
        for want, got in zip(old_pair, new_pair, strict=True):
            if (got.shape, got.encoding, got.dim_order) != (want.shape, want.encoding, want.dim_order):
                raise AssertionError("output metadata changed")
            np.testing.assert_array_equal(got.data["x"].view(np.uint16), want.data["x"].view(np.uint16))


def run(base, width, pages, layout, gather, rounds):
    rng = np.random.default_rng(386)
    tables, lengths = make_tables(width, pages, layout, rng)
    old, new = base.plan_spans, shared_page.plan_spans
    old_plan = old(tables, BS, lengths)
    new_plan = new(tables, BS, lengths)
    if [asdict(s) for s in old_plan] != [asdict(s) for s in new_plan]:
        raise AssertionError("certified spans, reader order or block streams changed")

    cases = {"plan": abba(lambda: shared_page.plan_spans(tables, BS, lengths), old, new, rounds)}
    if gather:
        n_blocks = 1 + max(max(t) for t in tables)
        kv = rng.integers(0, 65536, size=(n_blocks, HEADS, BS, 2 * DIM), dtype=np.uint16).view(np.float16)
        check_gather(kv, tables, lengths, old, new)
        cases["fresh plan + gather"] = abba(
            lambda: shared_paged.batch_gather(kv, tables, lengths, F16), old, new, rounds,
        )
    return {"readers": width, "max_tokens": pages * BS, "layout": layout, "spans": len(new_plan), "timings": cases}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--base-sha", required=True)
    p.add_argument("--candidate-sha", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    base = load_base(args.baseline)
    result = {
        "base_sha": args.base_sha, "candidate_sha": args.candidate_sha,
        "platform": platform.platform(), "numpy": np.__version__,
        "shape": {"block_size": BS, "kv_heads": HEADS, "head_dim": DIM},
        "cases": [run(base, *case, rounds=5) for case in (
            (4, 8192, "shared", False), (8, 2048, "regroup", False),
            (4, 1024, "private", False), (4, 128, "shared", True), (4, 512, "shared", True),
        )],
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("| Readers | Tokens | Layout | Stage | Base ms | Candidate ms | Paired speedup |")
    print("|---:|---:|---|---|---:|---:|---:|")
    for c in result["cases"]:
        for stage, r in c["timings"].items():
            print(f"| {c['readers']} | {c['max_tokens']} | {c['layout']} | {stage} | "
                  f"{r['base_median_ms']:.3f} | {r['candidate_median_ms']:.3f} | {r['paired_speedup']:.2f}x |")


if __name__ == "__main__":
    main()
