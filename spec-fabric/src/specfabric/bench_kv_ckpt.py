"""Matched ABBA benchmark for the compact KV rollback checkpoint in
adapters.py (_snapshot_caches / _restore_caches, used by MlxLocalDraft and
MlxVerifyGreedy).

Arms (old vs new, interleaved ABBA pairs, median wall-clock):

  ckpt_roundtrip — OLD: the checkpoint deep-copied EVERY cache's K/V
                   buffers at snapshot time and deep-copied the snapshot
                   again at restore — every layer's resident bytes copied
                   twice per speculative step that could wrap a window.
                   NEW: snapshot deep-copies only the caches that cannot
                   rewind in place (wrapped rotating windows, recurrent
                   state); trimmable layers stay live and roll back with
                   an in-place trim.

The fixture is a mixed cache list — N-1 trimmable KV caches plus one
RotatingKVCache-shaped cache about to wrap — each holding a real
(2, ctx, dim) buffer so copy cost tracks resident bytes. One snapshot +
restore round trip per timed call.

Usage:
    python3 -m specfabric.bench_kv_ckpt
    python3 -m specfabric.bench_kv_ckpt --quick --json
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import time

import numpy as np

from .adapters import _restore_caches, _snapshot_caches


def _abba(fn_a, fn_b, reps: int) -> tuple[float, float]:
    """Median seconds for arm A (old) and arm B (new), interleaved ABBA."""
    old_t, new_t = [], []
    for _ in range(reps):
        for fn, acc in ((fn_a, old_t), (fn_b, new_t), (fn_b, new_t), (fn_a, old_t)):
            t0 = time.perf_counter()
            fn()
            acc.append(time.perf_counter() - t0)
    return statistics.median(old_t), statistics.median(new_t)


class _FakeTrimmable:
    """KVCache-shaped fake with a real K/V payload so deepcopy cost is
    proportional to the cache's resident bytes."""

    def __init__(self, offset: int, payload: np.ndarray):
        self.offset = offset
        self.buf = payload  # (2, offset, dim) K/V stand-in

    def is_trimmable(self):
        return True

    def trim(self, n):
        self.offset = max(0, self.offset - n)


class _FakeRotating(_FakeTrimmable):
    """RotatingKVCache-shaped: refuses rewind once the window wraps."""

    def __init__(self, offset: int, payload: np.ndarray, max_size: int):
        super().__init__(offset, payload)
        self.max_size = max_size

    def is_trimmable(self):
        return self.offset < self.max_size


def _old_ckpt_roundtrip(caches):
    """Pre-change checkpoint: deepcopy every layer's K/V, restore by
    deepcopying the snapshot again."""
    ckpt = copy.deepcopy(caches)
    return copy.deepcopy(ckpt)


def bench_ckpt(n_layers: int, dim: int, ctx: int, rows: int, reps: int):
    rng = np.random.default_rng(3)
    payloads = [rng.standard_normal((2, ctx, dim)) for _ in range(n_layers)]

    def fresh_caches():
        return [_FakeTrimmable(ctx, p) for p in payloads[:-1]] + [
            _FakeRotating(ctx, payloads[-1], max_size=ctx)
        ]

    caches = fresh_caches()
    ckpt = _snapshot_caches(fresh_caches(), rows)
    assert any(s is None for s in ckpt) and ckpt[-1] is not None, "compact-ckpt shape break"

    def new_arm():
        # fresh objects per rep — restore trims the live caches in place
        nc = fresh_caches()
        snap = _snapshot_caches(nc, rows)
        return _restore_caches(nc, snap, rows)

    old_s, new_s = _abba(lambda: _old_ckpt_roundtrip(caches), new_arm, reps)
    return {
        "layers": n_layers,
        "ctx": ctx,
        "dim": dim,
        "old_ms": old_s * 1e3,
        "new_ms": new_s * 1e3,
        "speedup": old_s / new_s,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="fewer reps")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args()

    reps = 5 if args.quick else 9
    results = {"ckpt_roundtrip": bench_ckpt(n_layers=32, dim=128, ctx=2048, rows=9, reps=reps)}

    if args.json:
        print(json.dumps(results, indent=2, sort_keys=True))
    else:
        for name, r in results.items():
            print(f"{name}: old {r['old_ms']:.3f} ms -> new {r['new_ms']:.3f} ms ({r['speedup']:.2f}x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
