"""Time the NVMe prefix tier against the in-memory prefix it replaces, and check every byte.

    python tools/bench_ssd_kv.py DIR [--label MACHINE] [--tokens 16384] [--layers 28] [--heads 2] [--dim 128]

Each restore copies every layer into fresh destination arrays, as wire.Reader does on a
prefix hit. `memory` restores from the arrays the service keeps today; `disk` and
`disk+readahead` restore from ssd_kv with read-ahead depth 0 and 2. Every restore is
hashed and compared with the source. `cached_pages` counts the file's pages in the
Linux page cache (mincore), which shows page-cache use on filesystems that cache file
data there (ext4, xfs); ZFS caches in its ARC instead, so its count says nothing.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import mmap
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xkv import ssd_kv, wire
from xkv.tensor import BF16, EncodedTensor


def prefix(layers: int, heads: int, tokens: int, dim: int) -> list[tuple[EncodedTensor, EncodedTensor]]:
    rng = np.random.default_rng(0)
    out = []
    for _ in range(layers):
        k, v = (rng.integers(0, 1 << 16, (heads, tokens, dim), dtype=np.uint16) for _ in range(2))
        out.append((EncodedTensor(BF16, k.shape, data={"x": k}), EncodedTensor(BF16, v.shape, data={"x": v})))
    return out


def restore(layers) -> tuple[float, str]:
    """Timed copy of every layer into fresh arrays, then (untimed) the SHA-256 of what landed."""
    kept = []
    t0 = time.perf_counter()
    for i in range(len(layers)):
        for t in layers[i]:
            dst = np.empty_like(t.data["x"])
            dst[...] = t.data["x"]
            kept.append(dst)
    s = time.perf_counter() - t0
    h = hashlib.sha256()
    for dst in kept:
        h.update(dst)
    return s, h.hexdigest()


def cached_pages(fd: int, size: int) -> int | None:
    """How many of the file's pages sit in the Linux page cache."""
    if size == 0 or sys.platform != "linux":
        return None
    m = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    head = ctypes.c_char.from_buffer(m)
    vec = (ctypes.c_ubyte * -(-size // mmap.PAGESIZE))()
    try:
        rc = ctypes.CDLL(None).mincore(ctypes.c_void_p(ctypes.addressof(head)), ctypes.c_size_t(size), vec)
        return None if rc else sum(b & 1 for b in vec)
    finally:
        del head
        m.close()


def filesystem(path: str) -> str:
    try:
        return subprocess.check_output(["stat", "-f", "-c", "%T", path], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dir")
    p.add_argument("--label", default="", help="the machine, by model (receipts name no hostnames)")
    p.add_argument("--tokens", type=int, default=16384)
    p.add_argument("--layers", type=int, default=28)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--repeat", type=int, default=3)
    a = p.parse_args()
    src = prefix(a.layers, a.heads, a.tokens, a.dim)
    nbytes = sum(t.data["x"].nbytes for pair in src for t in pair)
    _, want = restore(src)
    out = {"machine": a.label, "fs": filesystem(a.dir), "load_avg": os.getloadavg(), "tokens": a.tokens,
           "layers": a.layers,
           "heads": a.heads, "dim": a.dim, "encoding": "bf16", "prefix_bytes": nbytes, "runs": {}}
    runs = out["runs"]
    runs["memory"] = {"restore_s": [], "exact": []}
    for _ in range(a.repeat):
        s, got = restore(src)
        runs["memory"]["restore_s"].append(s)
        runs["memory"]["exact"].append(got == want)
    for direct in (True, False):
        store = ssd_kv.BlockStore(a.dir, direct=direct)
        name = "direct" if store.direct else "buffered"
        if name in runs:
            store.close()
            continue
        spill = ssd_kv.PrefixSpill(store, depth=2)
        t0 = time.perf_counter()
        on_disk = spill.spill(wire._Prefix((), b"", src))
        write_s = time.perf_counter() - t0
        os.fsync(store.fd)
        file_size = os.fstat(store.fd).st_size
        r = runs[name] = {"open_direct": store.direct, "write_s": write_s, "file_bytes": file_size,
                          "cached_pages_after_write": cached_pages(store.fd, file_size)}
        layers = on_disk.layers
        assert isinstance(layers, ssd_kv.SpilledLayers)
        for depth, label in ((0, "restore_s"), (2, "readahead_restore_s")):
            r[label], r[label.replace("_s", "_exact")] = [], []
            for _ in range(a.repeat):
                layers._depth = depth
                layers.prefetch()
                s, got = restore(layers)
                r[label].append(s)
                r[label.replace("_s", "_exact")].append(got == want)
        r["cached_pages_after_reads"] = cached_pages(store.fd, file_size)
        spill.close()
    for r in runs.values():
        for key in [k for k in r if k.endswith("_s") and isinstance(r[k], list)]:
            r[key.replace("_s", "_median_s")] = float(np.median(r[key]))
            r[key.replace("_s", "_median_gib_s")] = nbytes / 2**30 / float(np.median(r[key]))
    out["all_exact"] = all(all(v) for r in runs.values() for k, v in r.items() if k.endswith("exact"))
    print(json.dumps(out, indent=2))
    return 0 if out["all_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
