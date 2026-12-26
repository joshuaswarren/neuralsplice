#!/usr/bin/env python3
"""Paired ABBA for XKV chunk framing: emit + CRC per layer, and blob parse.

Loads the base wire.py/codecs.py and the candidate into one process so ABBA legs
share the descriptor, tensors, sink and interpreter state. Timing covers the
Writer.layer emit path (slicing, chunk headers, tensor parts, frame CRC) and
Reader.push through wire.read; socket I/O is excluded, this is not tokens/s.

The record-backed Q8_0 fixture mirrors what the wire reader and page pool hand
to a relay: d/qs as field views of one packed Q8_0_BLOCK array.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xkv import codecs, wire
from xkv.tensor import BF16, Q8_0, EncodedTensor

HEADS, WIDTH, LAYERS = 8, 128, 4


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_base(wire_path, codecs_path):
    codecs_base = load_module("xkv._bench_base_codecs", codecs_path)
    wire_base = load_module("xkv._bench_base_wire", wire_path)
    wire_base.codecs = codecs_base
    return wire_base


def q8_record_backed(n, seed):
    rec = np.empty((HEADS, n, WIDTH // codecs.QK8_0), codecs.Q8_0_BLOCK)
    rng = np.random.default_rng(seed)
    rec["d"] = rng.random(rec.shape, dtype=np.float32).astype("<f2")
    rec["qs"] = rng.integers(-128, 128, (*rec.shape, codecs.QK8_0), dtype=np.int8)
    return EncodedTensor(Q8_0, (HEADS, n, WIDTH), data={"d": rec["d"], "qs": rec["qs"]})


def q8_split(n, seed):
    rng = np.random.default_rng(seed)
    d = rng.random((HEADS, n, WIDTH // codecs.QK8_0), dtype=np.float32).astype("<f2")
    qs = rng.integers(-128, 128, (*d.shape, codecs.QK8_0), dtype=np.int8)
    return EncodedTensor(Q8_0, (HEADS, n, WIDTH), data={"d": d, "qs": qs})


def bf16(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((HEADS, n, WIDTH), dtype=np.float32)
    from xkv.tensor import encode
    return encode(x, BF16)


def stream(module, desc, pairs, chunk, sink):
    w = module.Writer(sink, desc)
    w.tokens(np.arange(desc.n_tokens, dtype=np.uint32))
    for layer, (k, v) in enumerate(pairs):
        w.layer(layer, k, v, chunk)
    w.end()


def stream_bytes(module, desc, pairs, chunk):
    frames = []
    stream(module, desc, pairs, chunk, module.collect(frames))
    return b"".join(frames)


def abba(base, candidate, rounds):
    base()
    candidate()
    samples = []
    for _ in range(rounds):
        cycle = []
        for fn in (base, candidate, candidate, base):
            start = time.perf_counter_ns()
            fn()
            cycle.append((time.perf_counter_ns() - start) / 1e6)
        samples.append(cycle)
    return {
        "abba_ms": samples,
        "base_median_ms": statistics.median(t for a, _, _, d in samples for t in (a, d)),
        "candidate_median_ms": statistics.median(t for _, b, c, _ in samples for t in (b, c)),
        "paired_speedup": statistics.median((a + d) / (b + c) for a, b, c, d in samples),
    }


def run(base, n, chunk, rounds):
    rng_seed = 41
    cases = {}
    fixtures = {
        "q8_0 record-backed": (wire.TensorFormat(Q8_0),
                               [q8_record_backed(n, rng_seed + i) for i in range(2 * LAYERS)]),
        "q8_0 split fields": (wire.TensorFormat(Q8_0),
                              [q8_split(n, rng_seed + i) for i in range(2 * LAYERS)]),
        "bf16": (wire.TensorFormat(BF16), [bf16(n, rng_seed + i) for i in range(2 * LAYERS)]),
    }
    for name, (fmt, tensors) in fixtures.items():
        desc = wire.Descriptor("framing-bench", LAYERS, HEADS, WIDTH, WIDTH, "split_half", 1e4, n, 0, fmt, fmt)
        pairs = list(zip(tensors[:LAYERS], tensors[LAYERS:]))
        base_wire = stream_bytes(base, desc, pairs, chunk)
        cand_wire = stream_bytes(wire, desc, pairs, chunk)
        digest = hashlib.sha256(base_wire).hexdigest()
        if hashlib.sha256(cand_wire).hexdigest() != digest:
            raise AssertionError(f"candidate changed XKV frame bytes for {name}")
        seq_b, seq_c = base.read(base_wire), wire.read(cand_wire)
        for tb, tc in zip(seq_b.k + seq_b.v, seq_c.k + seq_c.v, strict=True):
            if not np.array_equal(tb.decode(), tc.decode()):
                raise AssertionError(f"candidate changed decoded tensors for {name}")
        stages = {
            "emit + frame/CRC": abba(
                lambda: stream(base, desc, pairs, chunk, lambda _: None),
                lambda: stream(wire, desc, pairs, chunk, lambda _: None), rounds),
            "parse + verify": abba(lambda: base.read(base_wire), lambda: wire.read(cand_wire), rounds),
        }
        cases[name] = {"wire_sha256": digest, "wire_bytes": len(base_wire), "stages": stages}
    return {"tokens": n, "chunk_tokens": chunk, "cases": cases}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True, help="base xkv/wire.py")
    p.add_argument("--baseline-codecs", type=Path, required=True, help="base xkv/codecs.py")
    p.add_argument("--base-sha", required=True)
    p.add_argument("--candidate-sha", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tokens", type=int, nargs="+", default=[8192])
    p.add_argument("--chunk-tokens", type=int, default=512)
    p.add_argument("--rounds", type=int, default=5)
    args = p.parse_args()
    base = load_base(args.baseline, args.baseline_codecs)
    result = {
        "base_sha": args.base_sha,
        "candidate_sha": args.candidate_sha,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "shape": {"layers": LAYERS, "kv_heads": HEADS, "head_dim": WIDTH},
        "cases": [run(base, n, args.chunk_tokens, args.rounds) for n in args.tokens],
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("| Context | Case | Stage | Base ms | Candidate ms | Paired speedup |")
    print("|---:|---|---|---:|---:|---:|")
    for case in result["cases"]:
        for name, row in case["cases"].items():
            for stage, s in row["stages"].items():
                print(f"| {case['tokens']} | {name} | {stage} | {s['base_median_ms']:.2f} | "
                      f"{s['candidate_median_ms']:.2f} | {s['paired_speedup']:.2f}x |")


if __name__ == "__main__":
    main()
