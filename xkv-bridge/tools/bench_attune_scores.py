#!/usr/bin/env python3
"""Matched ABBA of attune.score's CAOTE removal scoring, using an exact base attune.py."""

from __future__ import annotations

import argparse
import importlib.util
import math
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns, thread_time_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xkv import attune


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("xkv._bench_base_attune", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def workload(seed, n_layer, hq, hkv, n, d, m):
    """One spliced handoff: n_layer probes over a shared cache of n tokens,
    of which the trailing m positions are the spliced message."""
    rng = np.random.default_rng(seed)
    layers = []
    for _ in range(n_layer):
        logits = rng.normal(size=(hq, n)) * 3
        attention = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        layers.append((attention, rng.normal(size=(hkv, n, d))))
    message = np.arange(n - m, n)
    return layers, message


def measure(fn, layers, message, repeats):
    wall, cpu = perf_counter_ns(), thread_time_ns()
    for _ in range(repeats):
        fn(layers, message)
    end_cpu, end_wall = thread_time_ns(), perf_counter_ns()
    denom = 1_000 * repeats
    return (end_wall - wall) / denom, (end_cpu - cpu) / denom


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--base-sha", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    baseline, candidate = load_baseline(args.baseline), attune
    print(f"Base: {args.base_sha}; attune.score over one handoff; us/call")
    for name, n_layer, hq, hkv, n, d, m in (
        ("28L 40q/8kv 2K-msg of 4K", 28, 40, 8, 4096, 128, 2048),
        ("60L 64q/8kv 4K-msg of 16K", 60, 64, 8, 16384, 128, 4096),
        ("28L 40q/8kv 8K-msg of 8K", 28, 40, 8, 8192, 128, 8192),
    ):
        layers, message = workload(11, n_layer, hq, hkv, n, d, m)
        rec_old, ret_old = baseline.score(layers, message)
        rec_new, ret_new = candidate.score(layers, message)
        np.testing.assert_allclose(rec_new, rec_old, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(ret_new, ret_old, rtol=1e-12, atol=1e-14)
        # plan() top-k may legitimately swap entries whose scores sit within the
        # dgemv/dgemm reassociation noise of the cut; anything past the band is a bug.
        for share in (0.05, 0.25, 0.5, 1.0):
            plan_old = baseline.plan(rec_old, ret_old, recompute=share, retain=0.8)
            plan_new = candidate.plan(rec_new, ret_new, recompute=share, retain=0.8)
            if plan_old.recompute != plan_new.recompute:
                raise SystemExit(f"{name}: recompute picks changed at share={share}")
            m = len(ret_old)
            k = math.ceil(0.8 * m)
            cut_old = np.partition(ret_old, m - k)[m - k]
            cut_new = np.partition(ret_new, m - k)[m - k]
            band = 1e-10 * max(abs(cut_old), abs(cut_new), 1e-300)
            for i in set(plan_old.retain) ^ set(plan_new.retain):
                if abs(ret_old[i] - cut_old) > band or abs(ret_new[i] - cut_new) > band:
                    raise SystemExit(f"{name}: retain pick {i} moved off the cut band at share={share}")
        blocks = []
        for i in range(5):
            samples = [
                measure(arm.score, layers, message, args.repeats)
                for arm in (baseline, candidate, candidate, baseline)
            ]
            blocks.append(samples)
            wall, cpu = zip(*samples, strict=True)
            print(f"{name} #{i + 1} ABBA wall: {' '.join(f'{t:.0f}' for t in wall)}; "
                  f"CPU: {' '.join(f'{t:.0f}' for t in cpu)}")
        for j, clock in enumerate(("wall", "CPU")):
            ratios, base_us, candidate_us = [], [], []
            for block in blocks:
                a0, b0, b1, a1 = (sample[j] for sample in block)
                ratios.append((a0 + a1) / (b0 + b1))
                base_us.extend((a0, a1))
                candidate_us.extend((b0, b1))
            print(f"{name} {clock}: {statistics.median(base_us):.0f} -> {statistics.median(candidate_us):.0f} "
                  f"us/call; {statistics.median(ratios):.2f}x paired median", flush=True)


if __name__ == "__main__":
    main()
