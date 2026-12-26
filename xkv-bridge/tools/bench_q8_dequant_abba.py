#!/usr/bin/env python3
"""Compare Q8_0 CPU decode against a baseline checkout's xkv/codecs.py."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from statistics import median
from time import perf_counter_ns, thread_time_ns

import numpy as np

from xkv import codecs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="path to the baseline xkv/codecs.py")
    parser.add_argument("--tokens", type=int, nargs="+", default=[128, 2048, 8192])
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("baseline_codecs", args.baseline)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    arms = (baseline.q8_0_dequantize, codecs.q8_0_dequantize)
    rng = np.random.default_rng(42)
    print("tokens layout A_wall_ms B_wall_ms wall_x A_cpu_ms B_cpu_ms cpu_x")
    for tokens in args.tokens:
        records = np.empty((8, tokens + 16, 4), dtype=codecs.Q8_0_BLOCK)
        records["d"] = rng.uniform(0.001, 0.05, size=records.shape)
        records["qs"] = rng.integers(-128, 128, (*records.shape, 32), dtype=np.int8)
        window = records[:, 8 : tokens + 8]
        packed = window.copy()
        for layout, d, qs in (
            ("window", window["d"], window["qs"]),
            ("packed", packed["d"], packed["qs"]),
            ("split", packed["d"].copy(), packed["qs"].copy()),
        ):
            np.testing.assert_array_equal(arms[0](d, qs).view(np.uint32), arms[1](d, qs).view(np.uint32))
            wall, cpu = ([], []), ([], [])
            for r in range(args.rounds):
                for arm in ((0, 1, 1, 0) if r % 2 == 0 else (1, 0, 0, 1)):
                    w0, c0 = perf_counter_ns(), thread_time_ns()
                    arms[arm](d, qs)
                    cpu[arm].append((thread_time_ns() - c0) * 1e-6)
                    wall[arm].append((perf_counter_ns() - w0) * 1e-6)
            a, b = map(median, wall)
            c, e = map(median, cpu)
            print(f"{tokens} {layout:6} {a:.3f} {b:.3f} {a / b:.2f} {c:.3f} {e:.3f} {c / e:.2f}", flush=True)


if __name__ == "__main__":
    main()
