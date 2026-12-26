#!/usr/bin/env python3
"""Matched ABBA for the request-queue batch coalescer: flat-list scan vs the
indexed coalescer under a seeded arrival/drain workload.

Both arms run the SAME submit/drain script (same keys, same arrival order,
same drain caps) and both implement the same bucket rule (largest group,
lowest key on ties), so the drained batch sequences are identical - the bench
checks exact parity and no loss or duplication before reporting any timings.
The baseline pays a full queue scan and a rebuild on every tick; the coalescer
pays O(popped) plus a sort of the pending-key set.
"""
from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import layersplice.queue_coalesce as qc


def make_workload(seed, ticks, drain_cap):
    rng = random.Random(seed)
    keys = [f"req-class-{i}".encode() for i in range(48)]
    workload = []
    count = 0
    for _ in range(ticks):
        arrivals = tuple(
            (rng.choice(keys), count + offset) for offset in range(rng.randint(0, 24))
        )
        count += len(arrivals)
        workload.append((arrivals, rng.randint(1, drain_cap)))
    return workload, count


def run_workload(queue, workload, drain_cap):
    batches = []
    for arrivals, cap in workload:
        for key, item in arrivals:
            queue.submit(key, item)
        batches.append(tuple(queue.drain(cap)))
    # Draining a positive cap removes at least one item from a nonempty
    # queue. Use that fact to bound the tail even if an arm regresses.
    for _ in range(queue.pending()):
        if not queue.pending():
            break
        batches.append(tuple(queue.drain(drain_cap)))
    return batches, queue.pending()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--ticks", type=int, default=3000)
    parser.add_argument("--cap", type=int, default=32, help="max batch per tick")
    args = parser.parse_args(argv)

    if min(args.rounds, args.ticks, args.cap) < 1:
        parser.error("--rounds, --ticks, and --cap must be positive")

    def timed(cls, workload):
        queue = cls()
        start = time.perf_counter()
        result = run_workload(queue, workload, args.cap)
        return time.perf_counter() - start, result

    coalescer_times, flat_times, ratios = [], [], []
    for round_index in range(args.rounds):
        workload, submitted = make_workload(500 + round_index, args.ticks, args.cap)
        order = (qc.FlatQueue, qc.Coalescer, qc.Coalescer, qc.FlatQueue)
        trials = [timed(cls, workload) for cls in order]
        batches, pending = trials[0][1]
        if pending or any(result != (batches, 0) for _, result in trials[1:]):
            print(f"round {round_index}: mismatched drain sequences", file=sys.stderr)
            return 1
        if sorted(item for batch in batches for item in batch) != list(range(submitted)):
            print(f"round {round_index}: dropped or duplicated submissions", file=sys.stderr)
            return 1
        a0, b0, b1, a1 = [elapsed for elapsed, _ in trials]
        flat_times.extend((a0, a1))
        coalescer_times.extend((b0, b1))
        ratios.append((a0 + a1) / (b0 + b1))
        print(f"round {round_index}: {submitted} submissions; "
              f"ABBA ms {1000 * a0:.2f}, {1000 * b0:.2f}, {1000 * b1:.2f}, {1000 * a1:.2f}",
              flush=True)

    speedup = statistics.median(ratios)
    print(f"{args.rounds} ABBA blocks: flat-list scan {1000 * statistics.median(flat_times):.2f} ms "
          f"vs coalescer {1000 * statistics.median(coalescer_times):.2f} ms -> "
          f"{speedup:.2f}x matched median, identical drain sequences",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
