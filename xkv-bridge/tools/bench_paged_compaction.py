#!/usr/bin/env python3
"""Matched serving-round benchmark: exact git-base PagedBatch vs compacted PagedBatch.

Export xkv/{paged_batch.py,engines/shared_paged.py} from the base revision to
--baseline-dir. Both modules then use the same NumPy, page planner, inputs,
per-slot token lengths, and output contract in one process. Only gather is
in the timed region; registration and append happen outside it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from xkv.paged_batch import PagedBatch
from xkv.tensor import F16


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _baseline(root):
    engine = _load("xkv.engines._bench_base_shared_paged", root / "engines/shared_paged.py")
    batch = _load("xkv._bench_base_paged_batch", root / "paged_batch.py")
    batch.shared_paged = engine
    return batch.PagedBatch


def _serve(base_cls, width, prefix_pages, layout, fragmented, reps):
    rng = np.random.default_rng(386)
    h, bs, d, tail_pages = 8, 16, 128, 4
    pages = prefix_pages + width * tail_pages
    shape = (pages, h, bs, 2 * d) if layout == "HND" else (pages, bs, h, 2 * d)
    layer = rng.integers(0, 65536, size=shape, dtype=np.uint16).view(np.float16)
    if layout == "NHD":
        layer = layer.transpose(0, 2, 1, 3)
    prefix = rng.permutation(prefix_pages).tolist() if fragmented else list(range(prefix_pages))
    tables = [prefix + list(range(prefix_pages + a * tail_pages, prefix_pages + (a + 1) * tail_pages))
              for a in range(width)]
    lengths = [(prefix_pages + tail_pages - 1) * bs - a % 3 for a in range(width)]
    a, b = base_cls(layer, F16), PagedBatch(layer, F16)
    for p in (a, b):
        for table, n in zip(tables, lengths, strict=True):
            p.open(table, n)

    def parity():
        before, after = a.gather(), b.gather()
        if tuple(before) != tuple(after) or a.fetches != b.fetches:
            raise RuntimeError("slot order/identity or physical page schedule changed")
        for seq in before:
            for x, y in zip(before[seq], after[seq], strict=True):
                if (x.shape != y.shape or x.encoding != y.encoding or
                        not y.data["x"].flags.c_contiguous or
                        not np.array_equal(x.data["x"].view(np.uint16), y.data["x"].view(np.uint16))):
                    raise RuntimeError(f"bit parity failed for slot {seq}")

    parity()
    samples = {"steady": ([], []), "page_crossing": ([], [])}
    pools = (a, b)
    # Fresh page crossings at identical logical lengths for both arms, then
    # realistic in-page appends where the new implementation reuses the plan.
    for i in range(reps):
        for delta, mode in ((3, "page_crossing"), (1, "steady")):
            for p in pools:
                for seq in range(width):
                    p.append(seq, delta)
            for arm in ((0, 1) if i % 2 == 0 else (1, 0)):
                t0 = time.perf_counter_ns()
                out = pools[arm].gather()
                samples[mode][arm].append((time.perf_counter_ns() - t0) / 1e6)
                del out
            if i == 0:
                parity()
        # The supplied tables are finite. Rewind initial lengths only outside
        # timing, then warm the original page plan for the next crossing.
        for p in pools:
            for seq in range(width):
                p.append(seq, -4)
            p.gather()
    parity()

    summaries = {}
    for mode, (before_ms, after_ms) in samples.items():
        summaries[mode] = {
            "before_ms": before_ms, "after_ms": after_ms,
            "before_median_ms": statistics.median(before_ms),
            "after_median_ms": statistics.median(after_ms),
            "paired_speedup": statistics.median(x / y for x, y in zip(before_ms, after_ms, strict=True)),
        }
    return {"layout": layout, "width": width, "prefix_tokens": prefix_pages * bs,
            "fragmented": fragmented, "bit_parity": True,
            "baseline_intermediate_bytes": width * h * (max(lengths) + 4) * 2 * d * layer.itemsize,
            "compacted_intermediate_bytes": 0, "timing": summaries}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline-dir", type=Path, required=True)
    ap.add_argument("--baseline-sha", required=True)
    ap.add_argument("--json", type=Path, required=True)
    args = ap.parse_args()
    baseline = _baseline(args.baseline_dir)
    result = {"baseline_sha": args.baseline_sha, "platform": platform.platform(),
              "numpy": np.__version__, "cases": [
                  _serve(baseline, 4, 512, "HND", False, 6),
                  _serve(baseline, 8, 512, "HND", False, 6),
                  _serve(baseline, 8, 512, "NHD", True, 6),
              ]}
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print("Layout | Slots | Prefix | Steady speedup | Page crossing speedup | Bit parity")
    print("--- | ---: | ---: | ---: | ---: | ---")
    for c in result["cases"]:
        layout = c["layout"] + (" fragmented" if c["fragmented"] else " contiguous")
        print(f"{layout} | {c['width']} | {c['prefix_tokens']} | "
              f"{c['timing']['steady']['paired_speedup']:.2f}× | "
              f"{c['timing']['page_crossing']['paired_speedup']:.2f}× | exact")


if __name__ == "__main__":
    main()
