#!/usr/bin/env python3
"""Paired ABBA for the CPU portion of XKV's llama.cpp Q8_0 handoff.

Use the exact base ggml_state.py and the candidate in one process, sharing the
same wire/CRC code, read-only mmap, and tensors filled by the real wire reader.
Times parse, parse + framing, and emit + state-file write. This excludes socket
I/O, engine export/import, prefill and decode; it is not a tokens/s benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import mmap
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xkv import wire
from xkv.engines import ggml_state
from xkv.tensor import Q8_0, EncodedTensor

HEADS, WIDTH, LAYERS, CHUNK = 8, 128, 4, 1024


def load_base(path):
    spec = importlib.util.spec_from_file_location("xkv.engines._bench_base_ggml_state", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def state_file():
    if hasattr(os, "memfd_create"):
        return os.fdopen(os.memfd_create("xkv-q8-bench"), "w+b")
    return tempfile.TemporaryFile()


def fixture(n):
    rng = np.random.default_rng(906)

    def tensor():
        d = rng.random((HEADS, n, WIDTH // 32), dtype=np.float32).astype("<f2")
        qs = rng.integers(-128, 128, (*d.shape, 32), dtype=np.int8)
        return EncodedTensor(Q8_0, (HEADS, n, WIDTH), data={"d": d, "qs": qs})

    return ggml_state.GgmlSeqState(
        0, np.arange(n, dtype=np.int32), False, 0, 0,
        [tensor() for _ in range(LAYERS)], [tensor() for _ in range(LAYERS)],
    )


def frame(st, desc, ids, sink):
    writer = wire.Writer(sink, desc)
    writer.tokens(ids)
    for i, (k, v) in enumerate(zip(st.k, st.v, strict=True)):
        writer.layer(i, k, v, CHUNK)
    writer.end()


def emit_to_file(module, st, digest=False):
    # Mirrors LlamaServe.remote: stream parts instead of joining a full blob.
    with state_file() as f:
        f.writelines(module.emit_parts(st))
        f.flush()
        if digest:
            f.seek(0)
            return hashlib.file_digest(f, "sha256").hexdigest()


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


def run(base, n, rounds):
    initial = fixture(n)
    fmt = wire.format_of(initial.k[0])
    desc = wire.Descriptor("q8-bench", LAYERS, HEADS, WIDTH, WIDTH, "split_half", 1e4, n, 0, fmt, fmt)
    ids = np.arange(n, dtype=np.uint32)

    with state_file() as f:
        f.writelines(base.emit_parts(initial))
        f.flush()
        del initial
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as blob:
            def parse(module):
                return module.parse(blob, HEADS, WIDTH)

            # Freeze an actual wire-received fixture and prove frame parity before
            # timing. Collect frames once; timed framing does not buffer output.
            parts = []
            frame(parse(base), desc, ids, wire.collect(parts))
            wire_digest = hashlib.sha256()
            for part in parts:
                wire_digest.update(part)
            candidate_digest = hashlib.sha256()

            def hash_frame(frame_parts):
                for part in frame_parts:
                    candidate_digest.update(part)

            frame(parse(ggml_state), desc, ids, hash_frame)
            if wire_digest.digest() != candidate_digest.digest():
                raise AssertionError("candidate changed XKV frame bytes")
            seq = wire.read(b"".join(parts))
            del parts
            received = ggml_state.GgmlSeqState(0, np.arange(n, dtype=np.int32), False, 0, 0, seq.k, seq.v)
            expected = hashlib.sha256(blob).hexdigest()
            if any(emit_to_file(module, received, digest=True) != expected for module in (base, ggml_state)):
                raise AssertionError("receiver changed llama.cpp state bytes")

            def send(module):
                frame(parse(module), desc, ids, lambda _: None)

            return {
                "tokens": n,
                "state_bytes": len(blob),
                "wire_sha256": wire_digest.hexdigest(),
                "state_sha256": expected,
                "stages": {
                    "parse": abba(lambda: parse(base), lambda: parse(ggml_state), rounds),
                    "parse + frame/CRC": abba(lambda: send(base), lambda: send(ggml_state), rounds),
                    "emit + state-file write": abba(
                        lambda: emit_to_file(base, received), lambda: emit_to_file(ggml_state, received), rounds,
                    ),
                },
            }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--base-sha", required=True)
    p.add_argument("--candidate-sha", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tokens", type=int, nargs="+", default=[4096, 16384])
    p.add_argument("--rounds", type=int, default=5)
    args = p.parse_args()
    base = load_base(args.baseline)
    result = {
        "base_sha": args.base_sha,
        "candidate_sha": args.candidate_sha,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "shape": {"layers": LAYERS, "kv_heads": HEADS, "head_dim": WIDTH, "chunk_tokens": CHUNK},
        "cases": [run(base, n, args.rounds) for n in args.tokens],
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("| Context | Stage | Base ms | Candidate ms | Paired speedup |")
    print("|---:|---|---:|---:|---:|")
    for case in result["cases"]:
        for stage, row in case["stages"].items():
            print(f"| {case['tokens']} | {stage} | {row['base_median_ms']:.2f} | "
                  f"{row['candidate_median_ms']:.2f} | {row['paired_speedup']:.2f}x |")


if __name__ == "__main__":
    main()
