#!/usr/bin/env python3
"""Compare the scalar oracle with the public planner gate using matched ABBA."""

from __future__ import annotations

import random
import statistics
import struct
import sys
from pathlib import Path
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layersplice import planner


def main() -> None:
    if planner._numpy_parity_backend() is None:
        raise SystemExit("The candidate must have the NumPy backend enabled")
    width, repeats, blocks = 4096, 32, 5
    rng = random.Random(7)
    bits = struct.unpack(f"<{width}I", struct.pack(f"<{width}f", *(rng.uniform(0.5, 1) for _ in range(width))))
    ref = memoryview(struct.pack(f"<{width}I", *bits))
    scalar, public = planner._parity_ok_scalar, planner.parity_ok
    for ulps, expected in ((3, True), (5, False)):
        # Both perturbations preserve cosine. Put them at the last element
        # so this exercises the full fp32 ULP pass, not an early mismatch.
        got = memoryview(struct.pack(f"<{width}I", *bits[:-1], bits[-1] + ulps))
        for arm in (scalar, public):
            if arm(ref, got, 3) is not expected:
                raise SystemExit(f"Wrong warmup verdict for {ulps} ULP")
        ratios = []
        for block in range(blocks):
            ms = []
            for arm in (scalar, public, public, scalar):
                start = perf_counter_ns()
                verdicts = [arm(ref, got, 3) for _ in range(repeats)]
                ms.append((perf_counter_ns() - start) / (repeats * 1e6))
                if any(verdict is not expected for verdict in verdicts):
                    raise SystemExit(f"Parity disagreement in block {block} for {ulps} ULP")
            a0, b0, b1, a1 = ms
            ratios.append((a0 + a1) / (b0 + b1))
            print(f"{ulps} ULP, block {block + 1}: ABBA ms/call {a0:.3f}, {b0:.3f}, {b1:.3f}, {a1:.3f}")
        print(f"{width} fp32 elements, {ulps} ULP (passes={expected}): {statistics.median(ratios):.2f}x paired median")


if __name__ == "__main__":
    main()
