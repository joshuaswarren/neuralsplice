#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Matched ABBA microbenchmark for the window-parallel SSD-KV CRC verify.

Arm A (base): the serial per-window zlib.crc32 loop _verify_crc ran on
origin/main (one 16 MiB window at a time, GF(2)-combined in order).
Arm B (new): the worktree _verify_crc -- the same windows hashed on the
shared 4-thread CRC pool (zlib.crc32 releases the GIL), combined in the
same order. A corrupt window names the same index either way.

The statistic is median wall per record verify over a 256 MiB record
(16 windows) -- the size of a realistic spilled layer at decode scale.
Runs interleave A B B A | B A A B | A B B A (12 runs). Parity gate:
both arms must raise the identical window-named KVReadError on a
corrupted record, and both must pass the clean record.

    python xkv-bridge/tools/bench_ssd_kv_verify_ab.py [--mb 256] [--laps 12]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xkv import ssd_kv


def _serial_verify_crc(data: np.ndarray, rec: ssd_kv.Record) -> None:
    """The origin/main _verify_crc, verbatim."""
    import errno
    crc, expected = 0, rec.chunk_crcs
    for i, at in enumerate(range(0, len(data), ssd_kv.CRC_CHUNK)):
        window = data[at : at + ssd_kv.CRC_CHUNK]
        w_crc = zlib.crc32(window)
        if i < len(expected) and w_crc != expected[i]:
            raise ssd_kv.KVReadError(
                errno.EIO,
                f"NVMe KV record failed its CRC-32 in window {i} at byte {at}")
        crc = w_crc if at == 0 else ssd_kv._crc32_combine(crc, w_crc, len(window))
    if crc != rec.crc:
        raise ssd_kv.KVReadError(errno.EIO, "NVMe KV record failed its CRC-32")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=int, default=256)
    ap.add_argument("--laps", type=int, default=12)
    args = ap.parse_args()
    nbytes = args.mb << 20
    rng = np.random.default_rng(3)
    data = rng.integers(0, 256, nbytes, dtype=np.uint8)
    crc, windows = ssd_kv._crc32_chunks(data)
    rec = ssd_kv.Record(pages=(), nbytes=nbytes, crc=crc, chunk_crcs=windows)

    # parity gate: clean record passes on both arms; a flipped byte in
    # window 5 names window 5 on both arms
    ssd_kv._verify_crc(data, rec)
    _serial_verify_crc(data, rec)
    bad = data.copy()
    bad[5 * ssd_kv.CRC_CHUNK + 7] ^= 1
    for arm in (ssd_kv._verify_crc, _serial_verify_crc):
        try:
            arm(bad, rec)
        except ssd_kv.KVReadError as e:
            assert "window 5" in str(e), e
        else:
            raise AssertionError("corrupt record passed")

    seq = list(("ABBA" + "BAAB" + "ABBA")[: args.laps])
    times = {"A": [], "B": []}
    for who in seq:
        t0 = time.perf_counter()
        (_serial_verify_crc if who == "A" else ssd_kv._verify_crc)(data, rec)
        times[who].append(time.perf_counter() - t0)
    ma, mb = statistics.median(times["A"]), statistics.median(times["B"])
    print(f"record={args.mb}MiB windows={nbytes // ssd_kv.CRC_CHUNK} laps={args.laps}")
    print(f"A serial windows   median {ma * 1e3:.1f} ms")
    print(f"B pooled windows   median {mb * 1e3:.1f} ms")
    print(f"speedup {ma / mb:.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
