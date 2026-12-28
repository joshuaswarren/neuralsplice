"""CPU-only OECP fleet routing ABBA; no HTTP requests, engines or decode.

From the repository root:
  git show origin/main:composer/src/hccomposer/fleet_mesh.py > /tmp/base_mesh.py
  PYTHONPATH=composer/src python composer/tools/bench_fleet_mesh.py /tmp/base_mesh.py
"""

import argparse
import cProfile
import importlib.util
import pstats
import sys
from functools import partial
from pathlib import Path
from statistics import median
from time import thread_time
from timeit import Timer

from hccomposer import fleet_mesh


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("base_mesh", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def cases():
    short = [{"role": "user", "content": "hello"}]
    history = [{"role": "assistant" if i % 2 else "user", "content": "word " * 256} for i in range(128)]
    tools = [{"type": "function", "function": {"name": f"tool_{i}", "description": "word " * 128}} for i in range(64)]
    yield "short", {"messages": short}, 1500
    yield "128 messages", {"messages": history}, 700
    yield "64 tools", {"messages": short, "tools": tools}, 300
    for size, calls in [(32768, 40), (245760, 6)]:
        yield f"{size} IDs", {"prompt": list(range(size))}, calls


def planner(module, body, warm_key):
    router = module.FleetMeshRouter(module.m5_m2_rx9070_topology(), clock=lambda: 100.0)
    if warm_key:
        router._record_prefix_endpoint(warm_key, body["model"], "m2-unified")
    return partial(router.plan_route, body)


def compare(label, before, after, calls, rounds):
    # Exclude time descheduled on a shared runner. No I/O or worker threads.
    timers = [Timer(before, timer=thread_time), Timer(after, timer=thread_time)]
    samples = [[], []]
    for _ in range(rounds):
        for index in (0, 1, 1, 0):
            samples[index].append(timers[index].timeit(calls) * 1e6 / calls)
    a, b = map(median, samples)
    print(f"{label:28} {a:10.2f} {b:10.2f} {a / b:6.2f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--profile", action="store_true", help="also profile baseline warm plans")
    args = parser.parse_args()
    base = load_baseline(args.baseline)
    print(f"Median thread CPU time per call, {args.rounds} ABBA rounds")
    print(f"{'case':28} {'base us':>10} {'new us':>10}  speedup")
    for label, body, calls in cases():
        body["model"] = "splice/assistant"
        key = base.compute_prefix_hash(body)
        if not key or fleet_mesh.compute_prefix_hash(body) != key:
            raise AssertionError(f"prefix mismatch: {label}")
        for state, seed in [("miss", None), ("hit", key)]:
            before = planner(base, body, seed)
            after = planner(fleet_mesh, body, seed)
            plan = before()
            hits = [c.endpoint.id for c in plan.candidates if c.prefix_hit]
            if plan.as_dict() != after().as_dict() or hits != (["m2-unified"] if seed else []):
                raise AssertionError(f"route mismatch: {label} {state}")
            if args.profile and seed:
                with cProfile.Profile() as profile:
                    for _ in range(calls):
                        before()
                pstats.Stats(profile).strip_dirs().sort_stats("cumulative").print_stats(12)
            compare(f"plan/{state}/{label}", before, after, calls, args.rounds)
        if label == "128 messages":
            compare(
                "prefix/128 messages",
                partial(base.compute_prefix_hash, body),
                partial(fleet_mesh.compute_prefix_hash, body),
                calls,
                args.rounds,
            )


if __name__ == "__main__":
    main()
