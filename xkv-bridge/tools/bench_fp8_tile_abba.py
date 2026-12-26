"""Matched CPU ABBA for FP8 tile decode and shared paged attention.

Run with PYTHONPATH=xkv-bridge and pass the baseline checkout root.
"""

from __future__ import annotations

import argparse
import importlib.util
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from xkv import codecs, shared_page
from xkv.engines import shared_paged
from xkv.tensor import F8E4M3


def measure(before, after, calls, reverse):
    arms = (before, after)
    wall, cpu = ([], []), ([], [])
    for rep in range(10):
        order = (1, 0, 0, 1) if (rep + reverse) % 2 else (0, 1, 1, 0)
        for arm in order:
            fn = arms[arm]
            start, cpu_start = time.perf_counter_ns(), time.process_time_ns()
            for _ in range(calls):
                fn()
            cpu[arm].append((time.process_time_ns() - cpu_start) / (1000 * calls))
            wall[arm].append((time.perf_counter_ns() - start) / (1000 * calls))
    a, b = map(statistics.median, wall)
    ca, cb = map(statistics.median, cpu)
    print(f"{a:9.2f} {b:9.2f} {a / b:5.2f}x | {ca:9.2f} {cb:9.2f} {ca / cb:5.2f}x")


def run_case(before, layout, heads, dim, width, reverse):
    bs, prefix = 16, 48
    rng = np.random.default_rng(716)
    rows = rng.standard_normal((prefix + width, heads, bs, 2 * dim), dtype=np.float32)
    kv = codecs.f8e4m3_encode(rows)
    if layout == "NHD":
        kv = np.ascontiguousarray(kv.transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)
    tables = [[*range(prefix), prefix + i] for i in range(width)]
    lengths = [(prefix + 1) * bs - i for i in range(width)]
    spans = shared_page.plan_spans(tables, bs, lengths)
    queries = rng.standard_normal((width, heads, 1, dim), dtype=np.float32)
    k_scale = np.linspace(0.5, 1.0, heads, dtype=np.float32)
    v_scale = k_scale * 0.8

    for module in (before, shared_paged):
        reader = module.SharedReader(kv)
        out = module.fused_attention(kv, spans, tables, lengths, queries,
                                     F8E4M3, k_scale, v_scale, reader)
        if module is before:
            expected, fetches = out, reader.fetches
        else:
            np.testing.assert_array_equal(out.view(np.uint32), expected.view(np.uint32))
            assert reader.fetches == fetches

    fp8_scales = (k_scale[:, None, None], v_scale[:, None, None])

    def fused(module):
        return lambda: module.fused_attention(kv, spans, tables, lengths, queries,
                                              F8E4M3, k_scale, v_scale)

    label = f"{layout} H={heads} D={dim} B={width}"
    print(f"{label} tile  ", end=" ")
    measure(lambda: before._decode_block(kv[0], F8E4M3, k_scale, v_scale),
            lambda: shared_paged._decode_block(kv[0], F8E4M3, fp8_scales), 100, reverse)
    print(f"{label} fused ", end=" ")
    measure(fused(before), fused(shared_paged), 3, reverse)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    path = args.baseline / "xkv-bridge/xkv/engines/shared_paged.py"
    spec = importlib.util.spec_from_file_location("xkv.engines._baseline_shared_paged", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    print("case                      wall A us  wall B us ratio  |  CPU A us  CPU B us ratio")
    for layout in ("HND", "NHD"):
        for heads, dim, width in ((2, 64, 1), (8, 128, 4)):
            run_case(module, layout, heads, dim, width, args.reverse)


if __name__ == "__main__":
    main()
