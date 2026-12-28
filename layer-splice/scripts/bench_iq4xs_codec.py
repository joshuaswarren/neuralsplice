#!/usr/bin/env python3
"""ABBA bench: scalar vs vectorized IQ4_XS / INT8 KV codecs.

Arm A is the scalar codec; arm B is the vectorized path. With ``--base-file``
arm A is the unmodified codec module (as CI extracts it from the merge base);
without it, arm A is the in-tree ``_ref`` twin kept beside each vectorized
function. Both arms run identical inputs each rep; outputs must be
byte-identical (quantize) or list-identical (dequantize) every rep.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from layersplice import iq4xs_int8kv as codec


def _load_base(path: str):
    spec = importlib.util.spec_from_file_location("iq4xs_int8kv_base", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def abba(f_new, f_ref, arg, same, reps):
    a_ms, b_ms = [], []
    golden = f_ref(arg)
    assert same(f_new(arg), golden)
    for rep in range(reps):
        for tag in "ab" if rep % 2 == 0 else "ba":
            fn = f_ref if tag == "a" else f_new
            t = time.perf_counter()
            out = fn(arg)
            dt = time.perf_counter() - t
            assert same(out, golden)
            (a_ms if tag == "a" else b_ms).append(dt * 1e3)
    return statistics.median(a_ms), statistics.median(b_ms)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--values", type=int, default=1 << 20)
    ap.add_argument("--blocks", type=int, default=8192)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--base-file", default=None, help="scalar codec module to use as arm A")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    base = _load_base(args.base_file) if args.base_file else codec

    def ref(name):
        if args.base_file:
            return getattr(base, name)
        return getattr(codec, f"_{name}_ref")

    rng = np.random.default_rng(args.seed)
    n = args.values - (args.values % codec.STRATA_GROUP)
    values = (rng.standard_normal(n) * 4).tolist()

    results = {}

    a, b = abba(
        codec.llama_q8_0_quantize,
        ref("llama_q8_0_quantize"),
        values,
        lambda x, y: x == y,
        args.reps,
    )
    results["q8_0_quantize"] = (a, b)

    blob = codec.llama_q8_0_quantize(values)
    a, b = abba(
        codec.llama_q8_0_dequantize,
        ref("llama_q8_0_dequantize"),
        blob,
        lambda x, y: x == y,
        args.reps,
    )
    results["q8_0_dequantize"] = (a, b)

    a, b = abba(
        codec.strata_int8_quantize,
        ref("strata_int8_quantize"),
        values,
        lambda x, y: x == y,
        args.reps,
    )
    results["strata_int8_quant"] = (a, b)

    codes, scales = codec.strata_int8_quantize(values)
    a, b = abba(
        lambda arg: codec.strata_int8_dequantize(*arg),
        lambda arg: ref("strata_int8_dequantize")(*arg),
        (codes, scales),
        lambda x, y: x == y,
        args.reps,
    )
    results["strata_int8_dequant"] = (a, b)

    parts = []
    for _ in range(args.blocks):
        scale = float(rng.uniform(0.0, 4.0))
        sh = int(rng.integers(0, 65536))
        sl = rng.integers(0, 256, 4).astype(np.uint8).tobytes()
        qs = rng.integers(0, 256, codec.QK_K // 2).astype(np.uint8).tobytes()
        try:
            parts.append(codec.pack_iq4_xs_block(scale, sh, sl, qs))
        except ValueError:
            parts.append(codec.pack_iq4_xs_block(1.0, sh, sl, qs))
    iq4_blob = b"".join(parts)

    a, b = abba(
        codec.llama_iq4_xs_dequantize,
        ref("llama_iq4_xs_dequantize"),
        iq4_blob,
        lambda x, y: x == y,
        args.reps,
    )
    results["iq4_xs_llama_dq"] = (a, b)

    a, b = abba(
        codec.strata_iq4_xs_dequantize,
        ref("strata_iq4_xs_dequantize"),
        iq4_blob,
        lambda x, y: x == y,
        args.reps,
    )
    results["iq4_xs_strata_dq"] = (a, b)

    print(
        f"iq4xs_int8kv ABBA: {n} values, {args.blocks} iq4 superblocks, "
        f"reps={args.reps} (median ms, parity asserted every rep)"
    )
    report = {}
    for name, (ra, rb) in results.items():
        print(f"  {name:<20} ref {ra:9.1f} ms  vec {rb:8.1f} ms  speedup {ra / rb:6.2f}x")
        report[name] = {"ref_ms": ra, "vec_ms": rb, "speedup": ra / rb}
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
