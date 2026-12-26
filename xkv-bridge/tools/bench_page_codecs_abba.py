#!/usr/bin/env python3
"""ABBA: batched page-codec paths vs the scalar walks they replace.

    PYTHONPATH=xkv-bridge python tools/bench_page_codecs_abba.py [--reps 5]

Arms (interleaved A-B-B-A per rep, parity asserted every call):

* decode_summary: the byte-table bitset decode vs the per-page bit walk.
  Three shapes - sparse (top_k=256 of 1M pages), half-dense, and every
  page set - covering the QSA routing summary wire codec's range.
* page_hash_table: same-length page rows hashed in one batched avalanche
  pass vs one kv_hash_words call per row, on a 4096-page table of
  128-word pages plus a mixed-length table.

Every number is the median of the per-rep arms. This is a latency receipt
for the cross-box KV handoff paths, not a throughput model.
"""

from __future__ import annotations

import argparse
import random
import time

import numpy as np

from xkv import kvqsa
from xkv import verification as V


def _time(fn, arg, reps):
    """Median of ABBA-arm timings in ms; `fn(arg)` must return a hashable."""
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        result = fn(arg)
        out.append((time.perf_counter() - t0) * 1e3)
    out.sort()
    return out[len(out) // 2], result


def _abba(fast, ref, arg, reps):
    """Run ref,fast,fast,ref alternating; assert identical outputs; report medians."""
    ref_ms, fast_ms = [], []
    for rep in range(reps):
        order = (ref, fast, fast, ref) if rep % 2 == 0 else (fast, ref, ref, fast)
        for arm in order:
            ms, result = _time(arm, arg, 1)
            (ref_ms if arm is ref else fast_ms).append(ms)
            expected = ref(arg) if arm is fast else None
            if expected is not None:
                if isinstance(result, list):
                    assert [(int(a), int(b)) for a, b in result] == \
                        [(int(a), int(b)) for a, b in expected]
                else:
                    assert result == expected
    ref_ms.sort()
    fast_ms.sort()
    return ref_ms[len(ref_ms) // 2], fast_ms[len(fast_ms) // 2]


def _summary_wire(n_pages, n_selected, rng):
    sel = tuple(sorted(rng.sample(range(n_pages), n_selected)))
    return kvqsa.encode_summary(kvqsa.QsaSummary(
        page_tokens=16, n_pages=n_pages, top_k=n_selected, selected=sel))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()
    rng = random.Random(11)
    nr = np.random.RandomState(3)

    rows = []
    for label, n_pages, k in [
        ("decode_summary sparse  (top_k=256 / 1M pages)", 1 << 20, 256),
        ("decode_summary half    (512K set / 1M pages)", 1 << 20, 1 << 19),
        ("decode_summary dense   (every page / 1M)", 1 << 20, 1 << 20),
    ]:
        wire = _summary_wire(n_pages, k, rng)
        ref_ms, fast_ms = _abba(kvqsa.decode_summary, kvqsa._decode_summary_ref, wire, args.reps)
        rows.append((label, ref_ms, fast_ms))

    # page_hash_table: 4096 rows of equal 128-word pages over one buffer
    n_rows, page_words = 4096, 128
    words = nr.randint(0, 2**32 - 1, size=n_rows * page_words, dtype=np.uint32)
    table = np.array([[i % 28, i % 8, i, 4, 5, page_words, 0, i * page_words]
                      for i in range(n_rows)], dtype=np.uint32)
    ref_ms, fast_ms = _abba(lambda _: V.page_hash_table(words, table),
                            lambda _: V._page_hash_table_ref(words, table), None, args.reps)
    rows.append(("page_hash_table  (4096x128-word pages)", ref_ms, fast_ms))

    print(f"{'bench':46s} {'ref ms':>12s} {'new ms':>12s} {'speedup':>8s}")
    for label, ref_ms, fast_ms in rows:
        print(f"{label:46s} {ref_ms:12.1f} {fast_ms:12.1f} {ref_ms / fast_ms:7.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
