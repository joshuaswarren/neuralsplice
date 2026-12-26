#!/usr/bin/env python3
"""Run a real projection-to-attention seam; not an end-to-end model benchmark."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import platform
import struct
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

from tier2_ane.ane_compiler import make_blobfile
from tier2_ane.ane_runtime import DEFAULT_LOCK_PATH, _held_lock_fd
from tier2_ane.kv_handoff import Layout, Sample, mac_session


def projection(layout: Layout) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # A non-identity, exactly representable projection so the reference proves
    # that the GPU read the producer's output, not its input or a stale surface.
    perm = np.roll(np.arange(layout.dim), 1)
    gain = np.where(np.arange(layout.dim) % 2, np.float16(-0.5), np.float16(0.5))
    weights = np.zeros((layout.dim, layout.dim), dtype=np.float16)
    weights[perm, np.arange(layout.dim)] = gain
    return weights, perm, gain


def emit_projection(root: Path, layout: Layout) -> tuple[Path, Path]:
    dim, rows = layout.dim, layout.texels // layout.dim
    mil, weights = root / "model.mil", root / "weights.bin"
    definition = f'tensor<fp16, [{dim}, {dim}]>'
    blobfile = 'BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64))'
    mil.write_text(f'''program(1.3)
[buildInfo = dict<string, string>({{}})]
{{
  func main<ios18>(tensor<fp16, [{rows}, {dim}]> x) {{
    bool f = const()[name = string("f"), val = bool(false)];
    {definition} w = const()[name = string("w"), val = {definition}({blobfile})];
    tensor<fp16, [{rows}, {dim}]> kv = matmul(x = x, y = w, transpose_x = f, transpose_y = f)[name = string("kv")];
  }} -> (kv);
}}
''', encoding="utf-8")
    blob = bytearray(make_blobfile(projection(layout)[0]))
    # In-memory macOS compiler expects the same prefix as horizon_device.emit().
    struct.pack_into("<II", blob, 0, 1, 2)
    weights.write_bytes(blob)
    return mil, weights


def attention_reference(kv: np.ndarray, query: np.ndarray) -> np.ndarray:
    k, v = kv[:, 0].astype(np.float32), kv[:, 1].astype(np.float32)
    logits = np.einsum("lhtd,lhd->lht", k, query) / np.float32(math.sqrt(query.shape[-1]))
    weights = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    return np.einsum("lht,lhtd->lhd", weights, v)


def _summary(samples: list[Sample]) -> dict:
    def percentiles(values: list[int]) -> dict:
        return {"median_ns": median(values), "p95_ns": sorted(values)[math.ceil(0.95 * len(values)) - 1]}

    return {"prefill": percentiles([s.prefill_ns for s in samples]),
            "handoff": percentiles([s.attach_ns for s in samples]),
            "decode": percentiles([s.decode_ns for s in samples]),
            "combined": percentiles([s.prefill_ns + s.attach_ns + s.decode_ns for s in samples]),
            "copied_kv_bytes_per_sample": samples[0].copied_kv_bytes}


def benchmark(session, layout: Layout, *, quartets: int, seed: int) -> dict:
    if quartets < 1:
        raise ValueError("at least one ABBA quartet is needed")
    rng = np.random.default_rng(seed)
    _, perm, gain = projection(layout)
    arms: dict[bool, list[Sample]] = {False: [], True: []}
    max_error = 0.0

    # Warm both paths on the same handle; every paired measurement uses one
    # fixture and compares bytes, with a new fixture on the next quartet.
    for run in range(quartets + 1):
        x = rng.integers(-16, 17, size=layout.shape).astype(np.float16) * np.float16(1 / 16)
        q = rng.integers(-8, 9, size=layout.query_shape).astype(np.float32) * np.float32(1 / 8)
        reference = attention_reference(x[..., perm] * gain, q)
        samples = [(copied, session.sample(x, q, copied=copied)) for copied in (False, True, True, False)]
        first = None
        for copied, result in samples:
            if result.copied_kv_bytes != (layout.nbytes if copied else 0):
                raise ValueError("reported KV copy volume does not match the arm")
            if result.values.shape != layout.query_shape or result.values.dtype != np.float32:
                raise ValueError("decode result did not match the float32 query geometry")
            bits = result.values.view(np.uint32)
            if first is None:
                first = bits.copy()
            elif not np.array_equal(bits, first):
                raise ValueError("shared and copied decode are not bit-identical")
            if not np.allclose(result.values, reference, rtol=2e-4, atol=2e-4):
                raise ValueError("decode does not match the independently projected attention reference")
            max_error = max(max_error, float(np.max(np.abs(result.values - reference))))
            if run:
                arms[copied].append(result)

    return {"layout": layout.descriptor(), "seed": seed, "quartets": quartets,
            "samples_per_arm": 2 * quartets, "bit_exact_arms": True, "max_abs_reference_error": max_error,
            "shared": _summary(arms[False]), "copied": _summary(arms[True])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dylib", type=Path, required=True)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--quartets", type=int, default=5)
    ap.add_argument("--seed", type=int, default=385)
    args = ap.parse_args(argv)
    layout = Layout(args.layers, args.heads, args.tokens, args.dim)
    shader = Path(__file__).with_name("kv_handoff.metal")
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        ap.error("the live harness needs arm64 macOS")
    with ExitStack() as stack:
        if _held_lock_fd() is None:
            fd = os.open(DEFAULT_LOCK_PATH, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            stack.callback(os.close, fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        scratch = stack.enter_context(TemporaryDirectory(prefix="splice-kv-"))
        mil, weights = emit_projection(Path(scratch), layout)
        session = stack.enter_context(mac_session(args.dylib, mil, weights, shader, layout))
        result = benchmark(session, layout, quartets=args.quartets, seed=args.seed)
    result.update(workload="projection-to-decode-attention", os=platform.platform(), machine=platform.machine())
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
