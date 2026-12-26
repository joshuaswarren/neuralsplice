"""Measure aligned-tail XKV prefix spill and read-ahead restore on a real filesystem.

Run from the changed checkout with its Python environment:

    python xkv-bridge/tools/bench_ssd_kv_tail_abba.py DIR BASE/xkv-bridge/xkv/ssd_kv.py

Only ssd_kv.py differs between the two arms. Use a clean baseline checkout of
that file. DIR must accept O_DIRECT unless --buffered is given explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xkv import ssd_kv, wire
from xkv.tensor import BF16, EncodedTensor

LAYERS, HEADS, DIM, DEPTH = 28, 2, 128, 2


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("xkv._ssd_kv_baseline", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def fixture(tokens):
    shape = (HEADS, tokens, DIM)
    rng = np.random.default_rng(399)

    def tensor():
        # Distinct, finite BF16 words for each K/V and layer; no model download.
        return EncodedTensor(BF16, shape, data={"x": rng.integers(0x3D00, 0x4080, shape, dtype=np.uint16)})

    return wire._Prefix(("bench",), np.arange(tokens, dtype="<u4").tobytes(),
                        [(tensor(), tensor()) for _ in range(LAYERS)])


def sample(mod, directory, prefix, direct):
    store = mod.BlockStore(directory, direct=direct)
    spill = mod.PrefixSpill(store, depth=DEPTH)
    try:
        if store.direct != direct:
            raise RuntimeError("O_DIRECT unavailable on this directory; use --buffered for a separate run")
        t0 = time.perf_counter_ns()
        on_disk = spill.spill(prefix)
        t1 = time.perf_counter_ns()
        on_disk.layers.prefetch()
        restored = tuple(on_disk.layers)
        t2 = time.perf_counter_ns()
        if on_disk.tokens != prefix.tokens or on_disk.layout != prefix.layout:
            raise AssertionError("prefix metadata changed on restore")
        for got_layer, want_layer in zip(restored, prefix.layers, strict=True):
            for got, want in zip(got_layer, want_layer, strict=True):
                if (wire.format_of(got) != wire.format_of(want) or got.shape != want.shape
                        or got.data["x"].dtype != want.data["x"].dtype
                        or not np.array_equal(got.data["x"], want.data["x"])):
                    raise AssertionError("restored KV differs from input")
        sizes = (store.bytes_written, store.bytes_read)
        on_disk.layers.release()
        if store.used_pages:
            raise AssertionError("prefix release leaked pages")
        return ((t1 - t0) / 1e6, (t2 - t1) / 1e6), sizes
    finally:
        spill.close()


def summarize(rounds, order):
    a = [t for block in rounds for t, arm in zip(block, order, strict=True) if arm == "A"]
    b = [t for block in rounds for t, arm in zip(block, order, strict=True) if arm == "B"]
    ratios = [(a[i] + a[i + 1]) / (b[i] + b[i + 1]) for i in range(0, len(a), 2)]
    return {"A_median_ms": round(statistics.median(a), 3),
            "B_median_ms": round(statistics.median(b), 3),
            "paired_speedup": round(statistics.median(ratios), 3)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory")
    p.add_argument("baseline", type=Path)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--buffered", action="store_true")
    p.add_argument("--candidate-first", action="store_true", help="Reverse arm order (BAAB) to check order effects")
    args = p.parse_args()
    if args.rounds <= 0:
        p.error("rounds must be positive")
    arms = {"A": load_baseline(args.baseline), "B": ssd_kv}
    direct = not args.buffered
    order = "BAAB" if args.candidate_first else "ABBA"
    result = {"host": platform.node(), "kernel": platform.release(), "python": platform.python_version(),
              "numpy": np.__version__, "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
              else None, "direct": direct, "order": order, "rounds": args.rounds, "page_bytes": ssd_kv.PAGE,
              "layers": LAYERS, "heads": HEADS, "dim": DIM, "read_ahead": DEPTH,
              "source_sha256": {arm: hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
                                for arm, mod in arms.items()}, "cases": {}}
    for tokens in (128, 512, 1536, 2048):
        prefix = fixture(tokens)
        # One full untimed pass per arm (including the parity gate).
        sizes = {arm: sample(mod, args.directory, prefix, direct)[1] for arm, mod in arms.items()}
        spill_rounds, restore_rounds = [], []
        for _ in range(args.rounds):
            spill, restore = [], []
            for arm in order:
                (write_ms, read_ms), transferred = sample(arms[arm], args.directory, prefix, direct)
                if sizes[arm] != transferred:
                    raise AssertionError("I/O byte counts changed between repeats")
                spill.append(round(write_ms, 6))
                restore.append(round(read_ms, 6))
            spill_rounds.append(spill)
            restore_rounds.append(restore)
        result["cases"][str(tokens)] = {
            "layer_bytes": 2 * HEADS * tokens * DIM * np.dtype(np.uint16).itemsize,
            "io_write_read_bytes": sizes, "byte_parity_samples": len(order) * args.rounds,
            "spill": summarize(spill_rounds, order), "restore": summarize(restore_rounds, order),
            "spill_abba_ms": spill_rounds, "restore_abba_ms": restore_rounds,
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
