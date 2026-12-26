#!/usr/bin/env python3
"""Time and peak extra memory of the 8-bit KV codec paths, one layer's K at long context.

Peak is what numpy allocated above the inputs (tracemalloc), so it includes the
result. Prints a SHA-256 of each result so two checkouts can be compared bit for bit.
With MLX installed it also times the decode on the device, for blocks still packed as
received and for the same blocks split into fields, and for as many IQ4_XS values.
Device memory is not in the peak column.

    python tools/bench_q8_codec.py [--tokens 32768] [--heads 8] [--dim 128]
"""

from __future__ import annotations

import argparse
import hashlib
import time
import tracemalloc

import numpy as np

from xkv import codecs, tensor


def measure(fn, repeat: int):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    out = fn()
    peak = tracemalloc.get_traced_memory()[1] - base
    tracemalloc.stop()
    parts = out if isinstance(out, tuple) else (out,)
    digest = hashlib.sha256()
    for part in parts:
        digest.update(np.ascontiguousarray(part).tobytes())
    return best, peak, digest.hexdigest()[:16]


def device_cases(d, qs, shape):
    try:
        import mlx.core as mx
    except ImportError:
        return {}
    from xkv.engines import mlx_cache, mlx_iq4_xs

    rec = np.frombuffer(codecs.q8_0_pack(d, qs), codecs.Q8_0_BLOCK).reshape(d.shape).copy()
    iq4 = np.random.default_rng(1).integers(0, 256, (np.prod(shape) // 256, 136), dtype=np.uint8)
    iq4[:, :2] = np.frombuffer(np.float16(0.01).tobytes(), np.uint8)

    def kv(d, qs):
        t = tensor.EncodedTensor(tensor.Q8_0, shape, data={"d": d, "qs": qs})
        return lambda: np.asarray(mlx_cache._float(t, mx, mx.float16))

    return {
        "device q8_0 received": kv(rec["d"], rec["qs"]),
        "device q8_0 split": kv(d, qs),
        "device iq4_xs": lambda: np.asarray(mlx_iq4_xs.dequantize(iq4)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--rot", type=int, default=64, help="Hadamard chunk size")
    ap.add_argument("--repeat", type=int, default=3)
    a = ap.parse_args()

    x = np.random.default_rng(0).standard_normal((a.heads, a.tokens, a.dim)).astype(np.float32)
    d, qs = codecs.q8_0_quantize(x)
    wq, s, b = codecs.q8_0_to_mlx_affine8(d, qs, "f32")
    rotated = tensor.EncodedTensor(tensor.Q8_0, x.shape, hadamard=a.rot, data={"d": d, "qs": qs})

    cases = {
        "f8e4m3_encode": lambda: codecs.f8e4m3_encode(x),
        "q8_0_quantize": lambda: codecs.q8_0_quantize(x),
        "q8_0_dequantize": lambda: codecs.q8_0_dequantize(d, qs),
        "decode q8_0 rotated": rotated.decode,
        "encode q8_0 rotated": lambda: tuple(tensor.encode(x, tensor.Q8_0, hadamard=a.rot).data.values()),
        "q8_0 -> mlx_affine8": lambda: codecs.q8_0_to_mlx_affine8(d, qs, "f32"),
        "mlx_affine8 -> q8_0": lambda: codecs.mlx_affine8_to_q8_0(wq, s, b, 32, "f32")[:2],
        "mlx_affine8 dequantize": lambda: codecs.mlx_affine_dequantize(wq, s, b, 32, 8, "f32"),
        **device_cases(d, qs, x.shape),
    }
    print(f"shape {x.shape}, float32 input {x.nbytes / 2**20:.0f} MiB, numpy {np.__version__}")
    for name, fn in cases.items():
        best, peak, digest = measure(fn, a.repeat)
        print(f"{name:24s} {best * 1e3:9.1f} ms  peak {peak / 2**20:8.1f} MiB  sha256 {digest}")


if __name__ == "__main__":
    main()
