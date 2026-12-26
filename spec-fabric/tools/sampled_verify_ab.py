#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""ABBA x3 host benchmark for the sampled-verify draw path.

Arm A (base): the origin/main sampling helpers, verbatim -- sample_from
built a sorted dict of the positive entries, walked it, and rebuilt the
sorted dict a second time for the fall-through; residual_dist built the
full key union of p and q plus a vocab-size dict comprehension.
Arm B (new): the worktree sampling.py -- sample_from does one ascending
key pass, residual_dist one pass over p's keys.

The statistic is median wall per sampled-verify round: one bonus-token
sample_from on a full-vocab target distribution plus one rejection's
residual_dist + resample. Vocab 151k (llama-scale); dists are the same
objects for both arms. Runs interleave A B B A | B A A B | A B B A
(12 rounds). Parity gate: every draw and every residual distribution
must be identical between arms, or the bench refuses to report.

Usage: sampled_verify_ab.py [--laps N] [--vocab N]
"""
import argparse
import math
import random
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from specfabric.sampling import residual_dist, sample_from  # arm B


def a_sample_from(dist, u):
    """The origin/main sample_from, verbatim."""
    if not dist:
        raise Exception("cannot sample from an empty distribution")
    remaining = u
    sorted_d = {t: dist[t] for t in sorted(dist) if dist[t] > 0.0}
    for token, prob in sorted_d.items():
        remaining -= prob
        if remaining < 0.0:
            return token
    sorted_d2 = {t: dist[t] for t in sorted(dist) if dist[t] > 0.0}
    return next(reversed(list(sorted_d2.keys())))


def a_residual_dist(p_target, q):
    """The origin/main residual_dist, verbatim."""
    residual = {
        t: max(p_target.get(t, 0.0) - q.get(t, 0.0), 0.0)
        for t in set(p_target) | set(q)
    }
    total = math.fsum(residual.values())
    if total <= 0.0:
        return {t: p_target[t] for t in sorted(p_target) if p_target[t] > 0.0}
    return {t: v / total for t, v in residual.items() if v > 0.0}


def make_dists(vocab, rng):
    """A llama-scale target dist and a committed draft top-8 q."""
    raw = {t: rng.random() ** 4 for t in range(vocab)}
    raw[rng.randrange(vocab)] = 10.0  # a peak, like a real logit row
    total = math.fsum(raw.values())
    p = {t: v / total for t, v in raw.items()}
    top = sorted(p, key=lambda t: (-p[t], t))[:8]
    mass = math.fsum(p[t] for t in top)
    q = {t: p[t] / mass for t in top}
    return p, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--laps", type=int, default=12)
    ap.add_argument("--vocab", type=int, default=151936)
    args = ap.parse_args()
    rng = random.Random(11)
    p, q = make_dists(args.vocab, rng)
    draws = [rng.random() for _ in range(4)]
    seq = list(("ABBA" + "BAAB" + "ABBA")[:args.laps])
    times = {"A": [], "B": []}
    for who in seq:
        t0 = time.perf_counter()
        if who == "A":
            got = [a_sample_from(p, u) for u in draws]
            res = a_residual_dist(p, q)
            res_draw = a_sample_from(res, draws[0])
        else:
            got = [sample_from(p, u) for u in draws]
            res = residual_dist(p, q)
            res_draw = sample_from(res, draws[0])
        times[who].append(time.perf_counter() - t0)
        # parity gate, checked every lap
        assert got == [sample_from(p, u) for u in draws] == \
            [a_sample_from(p, u) for u in draws], "bonus draws differ"
        assert res == residual_dist(p, q) == a_residual_dist(p, q), \
            "residual distributions differ"
        assert res_draw == sample_from(res, draws[0]) == \
            a_sample_from(res, draws[0]), "resample draws differ"
    ma, mb = statistics.median(times["A"]), statistics.median(times["B"])
    print(f"vocab={args.vocab} laps={args.laps}")
    print(f"A sorted-dict arms   median {ma * 1e3:.3f} ms")
    print(f"B one-pass arms      median {mb * 1e3:.3f} ms")
    print(f"speedup {ma / mb:.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
