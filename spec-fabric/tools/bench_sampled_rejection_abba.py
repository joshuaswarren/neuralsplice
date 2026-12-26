#!/usr/bin/env python3
"""Time the base and candidate SF1 verifiers on the same rows and RNG streams."""

import argparse
import importlib.util
import json
import math
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "spec-fabric/src/specfabric/sampling.py"
sys.path.insert(0, str(ROOT / "spec-fabric/src"))

from specfabric.protocol import NO_TOKEN, VocabFingerprint
from specfabric.sampling import verify_sampled


def load_base(rev):
    sha = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{rev}^{{commit}}"],
        cwd=ROOT, text=True,
    ).strip()
    source = subprocess.check_output(["git", "show", f"{sha}:{SOURCE}"], cwd=ROOT)
    with tempfile.TemporaryDirectory(prefix="sf1-sampling-") as tmp:
        path = Path(tmp) / "sampling.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location("specfabric._sampling_base", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return sha, module.verify_sampled


def workload(support, *, shuffled=False, rejection=True):
    rng = random.Random(18128)
    vocab = VocabFingerprint(151936, 18128)
    ids = list(range(support))
    if shuffled:
        rng.shuffle(ids)
    raw = {t: rng.random() ** 4 for t in ids}
    mass = math.fsum(raw.values())
    p = {t: w / mass for t, w in raw.items()}
    prefix = ({10: 1.0}, {11: 1.0}, {12: 1.0})
    pick = ids[0]
    q = {pick: 0.5, **{t: 0.5 / 7 for t in ids[1:8]}}
    tokens = (10, 11, 12, pick)
    dists = (*prefix, p, p) if rejection else (*prefix, {pick: 1.0}, p)
    committed = (*prefix, q)
    count = 512 if support <= 64 else 4
    draws = [(0.5, 0.5, 0.5, 0.5, rng.random()) for _ in range(count)]
    return (0, vocab, dists, tokens, committed), draws


def run(fn, inputs, draws):
    return [fn(*inputs, iter(stream).__next__) for stream in draws]


def require_parity(expected, actual):
    if expected != actual:
        raise AssertionError("sampled verify verdict mismatch")


def negative_control(before):
    inputs, draws = workload(64, shuffled=True)
    expected = run(before, inputs, draws)
    actual = run(verify_sampled, inputs, draws)
    require_parity(expected, actual)
    if actual[0].resample_token == NO_TOKEN:
        raise AssertionError("negative control requires a real resample")
    actual[0] = replace(actual[0], resample_token=NO_TOKEN)
    try:
        require_parity(expected, actual)
    except AssertionError:
        return {"honest_case_passed": True, "gate_caught": True}
    raise AssertionError("parity gate accepted a corrupted replacement token")


def measure(before, support, order, *, shuffled=False, rejection=True):
    inputs, draws = workload(support, shuffled=shuffled, rejection=rejection)
    expected = run(before, inputs, draws)
    if any((verdict.resample_token != NO_TOKEN) != rejection for verdict in expected):
        raise AssertionError("workload did not exercise the expected verify path")
    require_parity(expected, run(verify_sampled, inputs, draws))
    arms = {"A": before, "B": verify_sampled}
    cpu_us = {"A": [], "B": []}
    wall_us = {"A": [], "B": []}
    for arm in order:
        fn = arms[arm]
        wall_start = time.perf_counter_ns()
        cpu_start = time.process_time_ns()
        actual = run(fn, inputs, draws)
        cpu_elapsed = time.process_time_ns() - cpu_start
        wall_elapsed = time.perf_counter_ns() - wall_start
        require_parity(expected, actual)
        cpu_us[arm].append(cpu_elapsed / len(draws) / 1e3)
        wall_us[arm].append(wall_elapsed / len(draws) / 1e3)
    a, b = (statistics.median(cpu_us[arm]) for arm in "AB")
    return {
        "target_support": support,
        "shuffled": shuffled,
        "rejection": rejection,
        "verdicts_per_lap": len(draws),
        "parity": "exact",
        "base_median_cpu_us": a,
        "candidate_median_cpu_us": b,
        "cpu_speedup": a / b,
        "cpu_us_per_verdict_by_arm": cpu_us,
        "wall_us_per_verdict_by_arm": wall_us,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Git revision of the unmodified verifier")
    parser.add_argument("--blocks", type=int, default=6, help="ABBA/BAAB blocks per workload")
    parser.add_argument("--reverse", action="store_true", help="Start in BAAB rather than ABBA order")
    parser.add_argument("--negative-control", action="store_true")
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("--blocks must be positive")
    sha, before = load_base(args.base)
    if args.negative_control:
        print(json.dumps(negative_control(before)))
        return
    orders = ("BAAB", "ABBA") if args.reverse else ("ABBA", "BAAB")
    order = "".join(orders[i % 2] for i in range(args.blocks))
    results = [
        measure(before, 64, order, shuffled=True),
        measure(before, 32768, order, shuffled=True),
        measure(before, 151936, order),
        measure(before, 151936, order, rejection=False),
    ]
    print(json.dumps({"base": sha, "python": platform.python_version(), "order": order,
                      "results": results}, indent=2))


if __name__ == "__main__":
    main()
