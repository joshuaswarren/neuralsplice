#!/usr/bin/env python3
"""Matched ABBA microbenchmark for the llama.cpp/HF K-order translation kernel.

The baseline arms are the pre-optimization permutation implementations.  The
optimized arms are ``xkv.rope.to_hf_order`` and ``xkv.rope.from_hf_order`` on a
realistic KV layer tensor.  Every arm checks strict bit equality before its
timings are reported.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xkv import rope


def ref_to_hf_order(k: np.ndarray) -> np.ndarray:
    p = rope.ggml_llama_permutation(k.shape[-1])
    out = np.empty_like(k)
    out[..., p] = k
    return out


def ref_from_hf_order(k: np.ndarray) -> np.ndarray:
    return k[..., rope.ggml_llama_permutation(k.shape[-1])]


def _time_once(fn: Callable[[], Any], inner: int) -> float:
    start = time.perf_counter()
    for _ in range(inner):
        fn()
    return (time.perf_counter() - start) / inner


def _abba_bench(
    baseline: Callable[[], np.ndarray],
    optimized: Callable[[], np.ndarray],
    *,
    rounds: int,
    inner: int,
) -> dict[str, Any]:
    ref = baseline()
    got = optimized()
    bit_exact = bool(np.array_equal(ref, got))
    times_a: list[float] = []
    times_b: list[float] = []
    # Warm both allocation paths before the measured palindromic ordering.
    baseline()
    optimized()
    for _ in range(rounds):
        times_a.append(_time_once(baseline, inner))
        times_b.append(_time_once(optimized, inner))
        times_b.append(_time_once(optimized, inner))
        times_a.append(_time_once(baseline, inner))
    a = statistics.median(times_a)
    b = statistics.median(times_b)
    return {
        "bit_exact": bit_exact,
        "baseline_ms": a * 1e3,
        "optimized_ms": b * 1e3,
        "wall_speedup_x": a / b if b else float("inf"),
        "samples": {"baseline": times_a, "optimized": times_b},
    }


def run_benchmark(
    *,
    heads: int = 2,
    tokens: int = 2048,
    dim: int = 128,
    rounds: int = 3,
    inner: int = 4,
) -> dict[str, Any]:
    rng = np.random.default_rng(20261227)
    hf = rng.standard_normal((heads, tokens, dim)).astype(np.float32)
    # Materialize the GGML-order input contiguously: in the cross-engine decode
    # path it comes from a freshly decoded/dequantized KV tensor, not a lazy view.
    ggml = np.ascontiguousarray(ref_from_hf_order(hf))
    arms = {
        "ggml_to_hf": _abba_bench(
            lambda: ref_to_hf_order(ggml),
            lambda: rope.to_hf_order(ggml, rope.GGML_LLAMA_PERMUTED),
            rounds=rounds,
            inner=inner,
        ),
        "hf_to_ggml": _abba_bench(
            lambda: ref_from_hf_order(hf),
            lambda: rope.from_hf_order(hf, rope.GGML_LLAMA_PERMUTED),
            rounds=rounds,
            inner=inner,
        ),
    }
    return {
        "shape": [heads, tokens, dim],
        "dtype": "float32",
        "rounds": rounds,
        "inner": inner,
        "arms": arms,
        "all_bit_exact": all(arm["bit_exact"] for arm in arms.values()),
        "combined_wall_speedup_x": statistics.mean(arm["wall_speedup_x"] for arm in arms.values()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Matched ABBA benchmark for GGML/HF RoPE-order translation")
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--inner", type=int, default=4)
    args = ap.parse_args(argv)
    report = run_benchmark(
        heads=args.heads,
        tokens=args.tokens,
        dim=args.dim,
        rounds=args.rounds,
        inner=args.inner,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["all_bit_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
