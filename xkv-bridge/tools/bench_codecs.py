#!/usr/bin/env python3
"""Matched ABBA microbenchmark for XKV KV-cache codecs (BF16, Q8_0, MLX affine 2/4/8-bit).

Compares the pre-PR unchunked/non-LUT reference implementations against the
L1-LUT + chunked in-place codecs in ``xkv.codecs`` on realistic KV layer
tensors, measuring:

- matched ABBA median wall-time speedup (A=baseline, B=optimized, B, A),
- peak ``tracemalloc`` RAM reduction, and
- strict bit-exact parity across every arm.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xkv import codecs  # noqa: E402


# ---------------------------------------------------------------------------
# Pre-PR reference codec implementations (exact pre-optimization baselines)
# ---------------------------------------------------------------------------

def ref_f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    nan = np.isnan(x)
    rounding = ((bits >> 16) & 1) + np.uint32(0x7FFF)
    out = ((bits + rounding) >> 16).astype(np.uint16)
    out[nan] = 0x7FC0
    return out


def ref_bf16_bits_to_f32(b: np.ndarray) -> np.ndarray:
    return (np.asarray(b, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def ref_q8_0_quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float32)
    lead = (*x.shape[:-1], x.shape[-1] // codecs.QK8_0)
    d = np.empty(lead, np.float16)
    qs = np.empty((*lead, codecs.QK8_0), np.int8)
    blocks, flat_d, flat_qs = x.reshape(-1, codecs.QK8_0), d.reshape(-1), qs.reshape(-1, codecs.QK8_0)
    step = codecs.CHUNK_VALUES // codecs.QK8_0
    for i in range(0, len(blocks), step):
        v = blocks[i : i + step]
        dd = np.max(np.abs(v), axis=-1) / np.float32(127.0)
        with np.errstate(divide="ignore"):
            idv = np.where(dd != 0, np.float32(1.0) / dd, np.float32(0.0))
        flat_d[i : i + step] = dd
        flat_qs[i : i + step] = codecs._roundf(v * idv[:, None])
    return d, qs


def ref_q8_0_dequantize(d: np.ndarray, qs: np.ndarray) -> np.ndarray:
    out = np.asarray(qs).astype(np.float32, order="C")
    out *= np.asarray(d, np.float16).astype(np.float32)[..., None]
    return out.reshape(*out.shape[:-2], out.shape[-2] * codecs.QK8_0)


def ref_mlx_affine_pack(q: np.ndarray, bits: int) -> np.ndarray:
    if bits == 8:
        return np.ascontiguousarray(q, dtype=np.uint8).view("<u4").astype(np.uint32, copy=False)
    per = 32 // bits
    q = np.asarray(q, dtype=np.uint32)
    q = q.reshape(*q.shape[:-1], q.shape[-1] // per, per)
    shifts = np.arange(per, dtype=np.uint32) * bits
    return np.bitwise_or.reduce(q << shifts, axis=-1).astype(np.uint32)


def ref_mlx_affine_unpack(wq: np.ndarray, bits: int) -> np.ndarray:
    if bits == 8:
        return codecs._u8_codes(wq).astype(np.uint32)
    per = 32 // bits
    shifts = np.arange(per, dtype=np.uint32) * bits
    q = (np.asarray(wq, dtype=np.uint32)[..., None] >> shifts) & np.uint32((1 << bits) - 1)
    return q.reshape(*q.shape[:-2], q.shape[-2] * per)


def ref_mlx_affine_dequantize(
    wq: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    group_size: int,
    bits: int,
    scale_dtype: str,
) -> np.ndarray:
    q = codecs._u8_codes(wq) if bits == 8 else ref_mlx_affine_unpack(wq, bits)
    q = q.reshape(*q.shape[:-1], q.shape[-1] // group_size, group_size)
    s, b = (
        np.broadcast_to(codecs.scales_to_f32(a, scale_dtype), q.shape[:-1]).reshape(-1, 1)
        for a in (scales, biases)
    )
    out = np.empty(q.shape, np.float32)
    flat_q, flat_out = q.reshape(-1, group_size), out.reshape(-1, group_size)
    step = max(1, codecs.CHUNK_VALUES // group_size)
    for i in range(0, len(flat_out), step):
        c = slice(i, i + step)
        product = codecs.round_to(s[c] * flat_q[c].astype(np.float32), scale_dtype)
        flat_out[c] = codecs.round_to(product + b[c], scale_dtype)
    return out.reshape(*out.shape[:-2], out.shape[-2] * group_size)


# ---------------------------------------------------------------------------
# ABBA timing & peak-memory harness
# ---------------------------------------------------------------------------

def _abba_bench(
    fn_a: Callable[[], Any],
    fn_b: Callable[[], Any],
    rounds: int,
    bit_exact: bool,
) -> dict[str, Any]:
    times_a: list[float] = []
    times_b: list[float] = []
    for _ in range(rounds):
        for label, fn in (("A", fn_a), ("B", fn_b), ("B", fn_b), ("A", fn_a)):
            gc.collect()
            t0 = time.perf_counter()
            fn()
            dt = time.perf_counter() - t0
            if label == "A":
                times_a.append(dt)
            else:
                times_b.append(dt)

    def _peak(fn: Callable[[], Any]) -> int:
        gc.collect()
        tracemalloc.start()
        try:
            base = tracemalloc.get_traced_memory()[0]
            fn()
            return max(0, tracemalloc.get_traced_memory()[1] - base)
        finally:
            tracemalloc.stop()

    med_a = statistics.median(times_a)
    med_b = statistics.median(times_b)
    peak_a = _peak(fn_a)
    peak_b = _peak(fn_b)
    return {
        "baseline_median_ms": round(med_a * 1e3, 3),
        "optimized_median_ms": round(med_b * 1e3, 3),
        "wall_speedup_x": round(med_a / max(med_b, 1e-12), 3),
        "baseline_peak_bytes": peak_a,
        "optimized_peak_bytes": peak_b,
        "peak_ram_reduction_x": round(peak_a / max(peak_b, 1), 3),
        "bit_exact": bit_exact,
    }


def run_benchmark(
    *,
    heads: int = 8,
    tokens: int = 1024,
    dim: int = 128,
    rounds: int = 3,
) -> dict[str, Any]:
    rng = np.random.default_rng(7)
    x = (rng.standard_normal((heads, tokens, dim)).astype(np.float32)) * 3.0
    bf16_bits = codecs.f32_to_bf16_bits(x)
    d_q8, qs_q8 = codecs.q8_0_quantize(x)

    q4 = rng.integers(0, 16, (heads, tokens, dim), dtype=np.uint32)
    wq4 = codecs.mlx_affine_pack(q4, 4)
    sb_shape = (heads, tokens, dim // 64)
    s_f32 = rng.random(sb_shape).astype(np.float32)
    b_f32 = rng.standard_normal(sb_shape).astype(np.float32)
    s_f16 = s_f32.astype(np.float16)
    b_f16 = b_f32.astype(np.float16)

    arms: dict[str, dict[str, Any]] = {}

    arms["f32_to_bf16_bits"] = _abba_bench(
        lambda: ref_f32_to_bf16_bits(x),
        lambda: codecs.f32_to_bf16_bits(x),
        rounds,
        bool(np.array_equal(ref_f32_to_bf16_bits(x), codecs.f32_to_bf16_bits(x))),
    )
    arms["bf16_bits_to_f32"] = _abba_bench(
        lambda: ref_bf16_bits_to_f32(bf16_bits),
        lambda: codecs.bf16_bits_to_f32(bf16_bits),
        rounds,
        bool(np.array_equal(ref_bf16_bits_to_f32(bf16_bits), codecs.bf16_bits_to_f32(bf16_bits))),
    )
    ref_d, ref_qs = ref_q8_0_quantize(x)
    opt_d, opt_qs = codecs.q8_0_quantize(x)
    arms["q8_0_quantize"] = _abba_bench(
        lambda: ref_q8_0_quantize(x),
        lambda: codecs.q8_0_quantize(x),
        rounds,
        bool(np.array_equal(ref_d, opt_d) and np.array_equal(ref_qs, opt_qs)),
    )
    arms["q8_0_dequantize"] = _abba_bench(
        lambda: ref_q8_0_dequantize(d_q8, qs_q8),
        lambda: codecs.q8_0_dequantize(d_q8, qs_q8),
        rounds,
        bool(np.array_equal(ref_q8_0_dequantize(d_q8, qs_q8), codecs.q8_0_dequantize(d_q8, qs_q8))),
    )
    arms["mlx_affine_pack_4bit"] = _abba_bench(
        lambda: ref_mlx_affine_pack(q4, 4),
        lambda: codecs.mlx_affine_pack(q4, 4),
        rounds,
        bool(np.array_equal(ref_mlx_affine_pack(q4, 4), codecs.mlx_affine_pack(q4, 4))),
    )
    arms["mlx_affine_unpack_4bit"] = _abba_bench(
        lambda: ref_mlx_affine_unpack(wq4, 4),
        lambda: codecs.mlx_affine_unpack(wq4, 4),
        rounds,
        bool(np.array_equal(ref_mlx_affine_unpack(wq4, 4), codecs.mlx_affine_unpack(wq4, 4))),
    )
    arms["mlx_affine_dequant_4bit_f32"] = _abba_bench(
        lambda: ref_mlx_affine_dequantize(wq4, s_f32, b_f32, 64, 4, "f32"),
        lambda: codecs.mlx_affine_dequantize(wq4, s_f32, b_f32, 64, 4, "f32"),
        rounds,
        bool(
            np.array_equal(
                ref_mlx_affine_dequantize(wq4, s_f32, b_f32, 64, 4, "f32"),
                codecs.mlx_affine_dequantize(wq4, s_f32, b_f32, 64, 4, "f32"),
            )
        ),
    )
    arms["mlx_affine_dequant_4bit_f16"] = _abba_bench(
        lambda: ref_mlx_affine_dequantize(wq4, s_f16, b_f16, 64, 4, "f16"),
        lambda: codecs.mlx_affine_dequantize(wq4, s_f16, b_f16, 64, 4, "f16"),
        rounds,
        bool(
            np.array_equal(
                ref_mlx_affine_dequantize(wq4, s_f16, b_f16, 64, 4, "f16"),
                codecs.mlx_affine_dequantize(wq4, s_f16, b_f16, 64, 4, "f16"),
            )
        ),
    )

    return {
        "schema": "xkv-codecs-bench/1",
        "shape": {"heads": heads, "tokens": tokens, "dim": dim, "rounds": rounds},
        "arms": arms,
        "all_bit_exact": all(a["bit_exact"] for a in arms.values()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Matched ABBA benchmark for XKV codecs")
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args(argv)
    report = run_benchmark(heads=args.heads, tokens=args.tokens, dim=args.dim, rounds=args.rounds)
    print(json.dumps(report, indent=2))
    return 0 if report["all_bit_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
