"""Matched ABBA microbenchmark for ssd_kv single-pass GF(2) CRC-32 and
reusable page-aligned write staging buffer vs the prior two-pass CRC +
per-write anonymous mmap baseline.

    python xkv-bridge/tools/bench_ssd_kv_crc_stage.py [--dir /tmp] [--mb 64] [--layers 6] [--rounds 5]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xkv import ssd_kv


def _baseline_crc32_chunks(data: np.ndarray) -> tuple[int, tuple[int, ...]]:
    crc, windows = 0, []
    for at in range(0, len(data), ssd_kv.CRC_CHUNK):
        window = data[at : at + ssd_kv.CRC_CHUNK]
        crc = zlib.crc32(window, crc)
        windows.append(zlib.crc32(window))
    return crc, tuple(windows)


def _baseline_verify_crc(data: np.ndarray, rec: ssd_kv.Record) -> None:
    crc, expected = 0, rec.chunk_crcs
    for i, at in enumerate(range(0, len(data), ssd_kv.CRC_CHUNK)):
        window = data[at : at + ssd_kv.CRC_CHUNK]
        crc = zlib.crc32(window, crc)
        if i < len(expected) and zlib.crc32(window) != expected[i]:
            raise ssd_kv.KVReadError(5, f"mismatch in window {i}")
    if crc != rec.crc:
        raise ssd_kv.KVReadError(5, "mismatch")


def _baseline_write(store: ssd_kv.BlockStore, parts: list[np.ndarray]) -> ssd_kv.Record:
    views = [memoryview(p).cast("B") for p in parts]
    n = sum(v.nbytes for v in views)
    pages = store._alloc(-(-n // store.page))
    buf = ssd_kv.aligned(len(pages) * store.page)
    o = 0
    for v in views:
        buf[o : o + v.nbytes] = np.frombuffer(v, np.uint8)
        o += v.nbytes
    crc, windows = _baseline_crc32_chunks(buf[:n])
    rec = ssd_kv.Record(pages, n, crc, windows)
    for i, first, count in ssd_kv._runs(pages):
        store._io(os.pwrite, buf[i * store.page : (i + count) * store.page], first * store.page)
    return rec


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", default=None, help="backing directory for the BlockStore file")
    p.add_argument("--mb", type=int, default=32, help="MiB per layer (default 32 -> 2 CRC windows)")
    p.add_argument("--layers", type=int, default=4, help="number of layers per round")
    p.add_argument("--rounds", type=int, default=5, help="ABBA round pairs")
    a = p.parse_args()

    nbytes = a.mb * (1 << 20)
    rng = np.random.default_rng(42)
    payloads = [rng.integers(0, 256, nbytes, dtype=np.uint8) for _ in range(a.layers)]
    # Verify bit-exact parity first.
    c_base, w_base = _baseline_crc32_chunks(payloads[0])
    c_opt, w_opt = ssd_kv._crc32_chunks(payloads[0])
    assert c_base == c_opt and w_base == w_opt, "CRC parity mismatch"
    sample_rec = ssd_kv.Record((), nbytes, c_opt, w_opt)
    _baseline_verify_crc(payloads[0], sample_rec)
    ssd_kv._verify_crc(payloads[0], sample_rec)

    crc_base_s, crc_opt_s = [], []
    vrf_base_s, vrf_opt_s = [], []
    wr_base_s, wr_opt_s = [], []

    def time_crc(fn) -> float:
        t0 = time.perf_counter()
        for arr in payloads:
            fn(arr)
        return time.perf_counter() - t0

    def time_verify(fn, recs: list[ssd_kv.Record]) -> float:
        t0 = time.perf_counter()
        for arr, rec in zip(payloads, recs, strict=True):
            fn(arr, rec)
        return time.perf_counter() - t0

    verify_recs = [ssd_kv.Record((), nbytes, *ssd_kv._crc32_chunks(arr)) for arr in payloads]

    with tempfile.TemporaryDirectory(dir=a.dir) as td:
        store_base = ssd_kv.BlockStore(td, direct=False)
        store_opt = ssd_kv.BlockStore(td, direct=False)
        try:
            # Warmup staging allocation on optimized store.
            r0 = store_opt.write([payloads[0]])
            store_opt.free(r0)
            for _ in range(a.rounds):
                for arm in ("A", "B", "B", "A"):
                    if arm == "A":
                        crc_base_s.append(time_crc(_baseline_crc32_chunks))
                        vrf_base_s.append(time_verify(_baseline_verify_crc, verify_recs))
                        t0 = time.perf_counter()
                        recs = [_baseline_write(store_base, [arr]) for arr in payloads]
                        wr_base_s.append(time.perf_counter() - t0)
                        for rec in recs:
                            store_base.free(rec)
                    else:
                        crc_opt_s.append(time_crc(ssd_kv._crc32_chunks))
                        vrf_opt_s.append(time_verify(ssd_kv._verify_crc, verify_recs))
                        t0 = time.perf_counter()
                        recs = [store_opt.write([arr]) for arr in payloads]
                        wr_opt_s.append(time.perf_counter() - t0)
                        for rec in recs:
                            store_opt.free(rec)
        finally:
            store_base.close()
            store_opt.close()

    def med(xs: list[float]) -> float:
        return float(np.median(xs))

    out = {
        "layer_mib": a.mb,
        "layers": a.layers,
        "total_mib_per_round": a.mb * a.layers,
        "crc_baseline_median_s": med(crc_base_s),
        "crc_optimized_median_s": med(crc_opt_s),
        "crc_speedup_x": med(crc_base_s) / med(crc_opt_s),
        "verify_baseline_median_s": med(vrf_base_s),
        "verify_optimized_median_s": med(vrf_opt_s),
        "verify_speedup_x": med(vrf_base_s) / med(vrf_opt_s),
        "write_baseline_median_s": med(wr_base_s),
        "write_optimized_median_s": med(wr_opt_s),
        "write_speedup_x": med(wr_base_s) / med(wr_opt_s),
        "crc_bit_exact": True,
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
