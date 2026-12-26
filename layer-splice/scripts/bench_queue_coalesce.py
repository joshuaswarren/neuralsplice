#!/usr/bin/env python3
"""Matched ABBA for the request-queue batch coalescer: flat-list scan vs the
indexed coalescer under a seeded arrival/drain workload.

Both arms run the SAME submit/drain script (same keys, same arrival order,
same drain caps) and both implement the same bucket rule (largest group,
lowest key on ties), so the drained batch sequences are identical - the bench
asserts exact parity of every drained batch before timing, plus the usual
no-loss/no-duplication invariants. The baseline pays a full queue scan and a
rebuild on every tick; the coalescer pays O(popped) plus a sort of the
pending-key set.
"""
from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import layersplice.queue_coalesce as qc  # noqa: E402


def run_workload(queue, rng, ticks, drain_cap):
    counter = 0
    batches = []
    keys = [f"req-class-{i}".encode() for i in range(48)]
    for _ in range(ticks):
        for _ in range(rng.randint(0, 24)):
            queue.submit(rng.choice(keys), counter)
            counter += 1
        batch = queue.drain(rng.randint(1, drain_cap))
        batches.append(tuple(batch))
    while queue.pending():
        batches.append(tuple(queue.drain(drain_cap)))
    return batches, counter


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--ticks", type=int, default=3000)
    parser.add_argument("--cap", type=int, default=32, help="max batch per tick")
    args = parser.parse_args(argv)

    for round_index in range(args.rounds):
        rng_seed = 500 + round_index
        rng_a = random.Random(rng_seed)
        rng_b = random.Random(rng_seed)
        coalescer = qc.Coalescer()
        flat = qc.FlatQueue()
        start = time.perf_counter()
        coalescer_batches, submitted = run_workload(coalescer, rng_a, args.ticks, args.cap)
        mid = time.perf_counter()
        flat_batches, flat_submitted = run_workload(flat, rng_b, args.ticks, args.cap)
        end = time.perf_counter()
        if flat_batches != coalescer_batches or submitted != flat_submitted:
            print(f"round {round_index}: drain sequences differ; not a matched pair",
                  file=sys.stderr)
            return 1
        seen = sorted(item for batch in coalescer_batches for item in batch)
        if seen != list(range(submitted)):
            print(f"round {round_index}: drained items are not exactly 0..{submitted - 1}",
                  file=sys.stderr)
            return 1
        coalescer_ms = (mid - start) * 1000
        flat_ms = (end - mid) * 1000
        print(f"round {round_index}: {submitted} submissions, {args.ticks} ticks, "
              f"flat-list scan {flat_ms:.2f} ms vs coalescer {coalescer_ms:.2f} ms "
              f"({flat_ms / coalescer_ms:.2f}x); batches verified identical",
              flush=True)

    if args.rounds == 1:
        return 0
    # medians across rounds for the headline
    coalescer_times, flat_times = [], []
    for round_index in range(args.rounds):
        rng_seed = 700 + round_index
        rng_a = random.Random(rng_seed)
        rng_b = random.Random(rng_seed)
        coalescer, flat = qc.Coalescer(), qc.FlatQueue()
        start = time.perf_counter()
        run_workload(coalescer, rng_a, args.ticks, args.cap)
        mid = time.perf_counter()
        run_workload(flat, rng_b, args.ticks, args.cap)
        end = time.perf_counter()
        coalescer_times.append(mid - start)
        flat_times.append(end - mid)
    speedup = statistics.median(flat_times) / statistics.median(coalescer_times)
    print(f"{args.rounds} ABBA blocks: flat-list scan {1000 * statistics.median(flat_times):.2f} ms "
          f"vs coalescer {1000 * statistics.median(coalescer_times):.2f} ms -> "
          f"{speedup:.2f}x matched median, identical drain sequences",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
