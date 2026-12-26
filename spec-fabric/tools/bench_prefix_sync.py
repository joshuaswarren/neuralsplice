#!/usr/bin/env python3
"""Matched ABBA of MLX's host-side cache reconciliation, with no model or GPU.

Both arms call the real MlxLocalDraft._ensure (including the caller's context
snapshot), with the same deterministic trimmable cache and forward stub.
This measures the CPU work before draft/verify forward, not model tokens/s.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from specfabric import adapters


class Cache:
    def __init__(self):
        self.trimmed = []

    def is_trimmable(self):
        return True

    def trim(self, count):
        self.trimmed.append(count)


def load_base(path):
    spec = importlib.util.spec_from_file_location("specfabric._compare_base_adapters", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.MlxLocalDraft


def fixtures(n, case):
    rng = random.Random(151936 + n)
    for _ in range(8):
        committed = [rng.randrange(151936) for _ in range(n)]
        context = committed + [200_001]
        fed = committed.copy()
        if case == "late_reject":
            fed[-3:] = [200_007, 200_008, 200_009]
            fed += [200_010, 200_011]
        elif case == "optimistic_overrun":
            fed += [200_003, 200_004, 200_005]
        elif case == "early_reconnect":
            fed[8] = 200_006
        yield context, fed


def sample(cls, context, fed):
    engine = cls.__new__(cls)
    cache = Cache()
    engine._cache = [cache]
    engine._fed = fed.copy()  # preparation excluded in both arms
    fed_rows = []
    engine._forward = fed_rows.append
    start = time.perf_counter_ns()
    engine._ensure(list(context))  # same snapshot as propose()/verify()
    elapsed = time.perf_counter_ns() - start
    return elapsed, (engine._fed, cache.trimmed, fed_rows)


def run(before, n, case, rounds):
    after = adapters.MlxLocalDraft
    inputs = list(fixtures(n, case))
    oracle = []
    for context, fed in inputs:
        want = sample(before, context, fed)[1]
        if sample(after, context, fed)[1] != want or want[0] != context[:-1]:
            raise AssertionError(f"different trim, refill or final KV ledger for {n} {case}")
        oracle.append(want)

    def arm(cls):
        times = []
        for (context, fed), want in zip(inputs, oracle, strict=True):
            dt, out = sample(cls, context, fed)
            if out != want:
                raise AssertionError("timed arm diverged from the verified base")
            times.append(dt / 1e6)
        return statistics.median(times)

    samples = [[arm(cls) for cls in (before, after, after, before)] for _ in range(rounds)]
    return {
        "tokens": n, "case": case, "ms_abba": samples,
        "base_median_ms": statistics.median(t for a, _, _, d in samples for t in (a, d)),
        "candidate_median_ms": statistics.median(t for _, b, c, _ in samples for t in (b, c)),
        "paired_speedup": statistics.median((a + d) / (b + c) for a, b, c, d in samples),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--base-sha", required=True)
    p.add_argument("--candidate-sha", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    before = load_base(args.baseline)
    result = {
        "base_sha": args.base_sha, "candidate_sha": args.candidate_sha,
        "platform": platform.platform(), "python": platform.python_version(),
        "cases": [run(before, n, case, rounds=5) for n, case in (
            (4096, "late_reject"), (131072, "late_reject"),
            (131072, "optimistic_overrun"), (131072, "full_match"), (131072, "early_reconnect"),
        )],
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("| Tokens | Case | Base ms | Candidate ms | Paired speedup |")
    print("|---:|---|---:|---:|---:|")
    for r in result["cases"]:
        print(f"| {r['tokens']} | {r['case']} | {r['base_median_ms']:.4f} | "
              f"{r['candidate_median_ms']:.4f} | {r['paired_speedup']:.3f}x |")


if __name__ == "__main__":
    main()
