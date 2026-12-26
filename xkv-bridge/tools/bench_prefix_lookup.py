#!/usr/bin/env python3
"""Matched ABBA of the live XKV cache selector, using an exact base node.py."""

from __future__ import annotations

import argparse
import importlib.util
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns, thread_time_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xkv import node, wire


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("xkv._bench_base_node", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod._advertise


def workload(n, shared):
    # Four resident sessions and five request traces (four hits and one
    # miss). Include a common system prompt and keep request arrays and
    # stored bytes separate, as on the actual pre-connect path. These
    # snapshots have no descriptor so the benchmark does not re-digest
    # any partial hit's KV payload; it isolates token selection.
    common = np.arange(n, dtype="<u4")
    entries = {}
    requests = []
    for i in range(node.PREFIX_CACHE_SLOTS + 1):
        ids = common.copy()
        ids[shared:] ^= np.uint32((i + 1) << 20)
        key = ("model", str(i))
        if i < node.PREFIX_CACHE_SLOTS:
            snap = wire._Prefix((), ids.tobytes(), ())
            entries[key] = snap
            requests.append((ids, (key, snap)))
        else:
            requests.append((ids, None))
    return entries, requests


def measure(fn, entries, requests, repeats):
    wall, cpu = perf_counter_ns(), thread_time_ns()
    for _ in range(repeats):
        for ids, _ in requests:
            fn(entries, ids, len(ids))
    end_cpu, end_wall = thread_time_ns(), perf_counter_ns()
    denom = 1_000 * repeats * len(requests)
    return (end_wall - wall) / denom, (end_cpu - cpu) / denom


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--base-sha", required=True)
    args = parser.parse_args()
    baseline, candidate = load_baseline(args.baseline), node._advertise
    print(f"Base: {args.base_sha}; 4 resident slots, 80% full hits, 20% misses; us/lookup")
    for name, n, shared in (
        ("short control", 128, 32),
        ("32K early split", 32768, 128),
        ("128K early split", 131072, 128),
        ("128K late split", 131072, 65535),
    ):
        entries, requests = workload(n, shared)
        for arm in (baseline, candidate):
            for ids, expected in requests:
                got = arm(entries, ids, n)
                if got != expected or (expected is not None and got[1] is not expected[1]):
                    raise SystemExit(f"{name}: changed selected snapshot")
        blocks = []
        for i in range(7):
            samples = [measure(arm, entries, requests, 120) for arm in (baseline, candidate, candidate, baseline)]
            blocks.append(samples)
            wall, cpu = zip(*samples, strict=True)
            print(f"{name} #{i + 1} ABBA wall: {' '.join(f'{t:.3f}' for t in wall)}; "
                  f"CPU: {' '.join(f'{t:.3f}' for t in cpu)}")
        # CPU time isolates the selector from host descheduling; wall time
        # is reported separately, with the identical order and workload.
        for j, clock in enumerate(("wall", "CPU")):
            ratios, base_us, candidate_us = [], [], []
            for block in blocks:
                a0, b0, b1, a1 = (sample[j] for sample in block)
                ratios.append((a0 + a1) / (b0 + b1))
                base_us.extend((a0, a1))
                candidate_us.extend((b0, b1))
            print(f"{name} {clock}: {statistics.median(base_us):.3f} -> {statistics.median(candidate_us):.3f} "
                  f"us/lookup; {statistics.median(ratios):.2f}x paired median", flush=True)


if __name__ == "__main__":
    main()
