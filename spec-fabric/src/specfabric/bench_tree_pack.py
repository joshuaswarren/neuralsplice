"""Matched ABBA before/after benchmark harness for speculative draft-tree batch packing.

Compares:
  - BEFORE (baseline): serial root-to-leaf chain verification (`serial_chain_attention`),
    which evaluates every branch independently and re-reads the prefix KV cache
    once per leaf chain.
  - AFTER (packed): single-forward masked tree verification (`packed_tree_attention`
    for single-request trees, `packed_batch_tree_attention` for B-request shared-
    prefix batches), reading prefix KV ONCE and packing every shared ancestor
    node into a single row with compact uint64 ancestor bitmasks.

Every benchmark cell runs interleaved ABBA pairs, checks numerical parity
against the serial baseline, and reports exact token-row reduction, prefix KV
read reduction, wall-clock median latency speedup, and full-tree vs linear
`best_chain()` expected accepted tokens.

Usage:
    python3 -m specfabric.bench_tree_pack --quick
    python3 -m specfabric.bench_tree_pack --json
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import ctypes.util
import json
import statistics
import time
from typing import Any, Iterator

import numpy as np


@contextmanager
def _single_thread_blas() -> Iterator[None]:
    """Pin OpenBLAS to 1 thread during microbenchmarks to prevent thread-pool oversubscription."""
    try:
        import threadpoolctl  # type: ignore[import-not-found]
    except ImportError:
        threadpoolctl = None

    if threadpoolctl is not None:
        with threadpoolctl.threadpool_limits(limits=1):
            yield
        return

    # Fallback: locate already-loaded libopenblas via numpy's shared libraries or RTLD_DEFAULT.
    set_fn = None
    get_fn = None
    prev_threads = None
    candidates: list[Any] = [ctypes.CDLL(None)]
    try:
        import glob
        import os

        np_dir = os.path.dirname(np.__file__)
        for pat in (
            os.path.join(np_dir, "..", "numpy.libs", "lib*openblas*.so*"),
            os.path.join(np_dir, ".libs", "lib*openblas*.so*"),
        ):
            for path in glob.glob(pat):
                try:
                    candidates.append(ctypes.CDLL(path))
                except OSError:
                    pass
    except Exception:
        pass

    symbol_pairs = (
        ("openblas_set_num_threads", "openblas_get_num_threads"),
        ("scipy_openblas_set_num_threads64_", "scipy_openblas_get_num_threads64_"),
        ("scipy_openblas_set_num_threads", "scipy_openblas_get_num_threads"),
    )
    for lib in candidates:
        for set_name, get_name in symbol_pairs:
            sf = getattr(lib, set_name, None)
            gf = getattr(lib, get_name, None)
            if sf is not None and gf is not None:
                sf.argtypes = [ctypes.c_int]
                sf.restype = None
                gf.argtypes = []
                gf.restype = ctypes.c_int
                set_fn, get_fn = sf, gf
                break
        if set_fn is not None:
            break

    if set_fn is not None and get_fn is not None:
        prev_threads = int(get_fn())
        set_fn(1)
    try:
        yield
    finally:
        if set_fn is not None and prev_threads is not None and prev_threads > 0:
            set_fn(prev_threads)

from .spec_tree import TreeCost, build_spec_tree
from .tree_pack import (
    build_batch_attention_mask,
    build_tree_attention_mask,
    pack_draft_tree,
    pack_draft_tree_batch,
    packed_batch_tree_attention,
    packed_tree_attention,
    serial_chain_attention,
)


def _synthetic_branching_tree(
    *,
    depth: int = 4,
    branch_width: int = 3,
    max_nodes: int = 24,
    seed: int = 0,
):
    """Build a realistic cost-pruned branching draft tree with non-trivial sibling mass."""
    rng = np.random.default_rng(seed)

    def oracle(prefix: tuple[int, ...]):
        level = len(prefix)
        if level >= depth:
            return ()
        base_tok = 100 + level * 50 + (sum(prefix) % 17)
        # Keep top branches competitive so the pruner retains genuine tree width.
        raw = rng.uniform(0.25, 0.55, size=branch_width)
        probs = raw / raw.sum()
        order = np.argsort(-probs)
        return tuple((int(base_tok + i), float(probs[i])) for i in order)

    cost = TreeCost(
        fixed_cost=1.0,
        row_cost=0.005,
        expand_cost=0.0,
        max_nodes=max_nodes,
        max_depth=depth,
        max_expansions=max_nodes,
        branch_width=branch_width,
    )
    return build_spec_tree(oracle, cost=cost)


def bench_single_tree(
    *,
    prefix_len: int = 1024,
    n_heads: int = 8,
    head_dim: int = 128,
    depth: int = 4,
    branch_width: int = 3,
    max_nodes: int = 24,
    reps: int = 6,
    seed: int = 7,
) -> dict[str, Any]:
    """Matched ABBA benchmark: serial chain verification vs packed single-forward tree."""
    tree = _synthetic_branching_tree(depth=depth, branch_width=branch_width, max_nodes=max_nodes, seed=seed)
    packed = pack_draft_tree(tree, root_token=42, base_pos=prefix_len)
    n = packed.packed_rows

    rng = np.random.default_rng(seed + 1)
    q = rng.standard_normal((n_heads, n, head_dim), dtype=np.float32) * 0.1
    k = rng.standard_normal((n_heads, n, head_dim), dtype=np.float32) * 0.1
    v = rng.standard_normal((n_heads, n, head_dim), dtype=np.float32) * 0.1
    kp = rng.standard_normal((n_heads, prefix_len, head_dim), dtype=np.float32) * 0.1
    vp = rng.standard_normal((n_heads, prefix_len, head_dim), dtype=np.float32) * 0.1

    tree_mask = build_tree_attention_mask(packed, additive=False)
    before_counts: dict[str, int] = {}
    after_counts: dict[str, int] = {}
    ref_out = serial_chain_attention(q, k, v, kp, vp, packed, read_counter=before_counts)
    opt_out = packed_tree_attention(q, k, v, kp, vp, packed, tree_mask=tree_mask, read_counter=after_counts)
    max_abs_diff = float(np.max(np.abs(ref_out - opt_out)))
    if max_abs_diff >= 1e-4:
        raise AssertionError(f"packed tree attention parity mismatch: max_abs_diff={max_abs_diff}")

    # Interleaved ABBA schedule to cancel thermal/cache drift.
    before_ms: list[float] = []
    after_ms: list[float] = []
    with _single_thread_blas():
        for rep in range(reps):
            order = ("A", "B", "B", "A") if rep % 2 == 0 else ("B", "A", "A", "B")
            for arm in order:
                t0 = time.perf_counter()
                if arm == "A":
                    serial_chain_attention(q, k, v, kp, vp, packed)
                    before_ms.append((time.perf_counter() - t0) * 1e3)
                else:
                    packed_tree_attention(q, k, v, kp, vp, packed, tree_mask=tree_mask)
                    after_ms.append((time.perf_counter() - t0) * 1e3)

    med_before = statistics.median(before_ms)
    med_after = statistics.median(after_ms)
    return {
        "mode": "single_tree",
        "prefix_len": prefix_len,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "packed_rows": packed.packed_rows,
        "unpacked_chain_rows": packed.unpacked_chain_rows,
        "leaf_chains": len(packed.leaf_paths()),
        "row_reduction_ratio": round(packed.row_reduction_ratio, 3),
        "prefix_kv_reads_before": before_counts["prefix_kv_reads"],
        "prefix_kv_reads_after": after_counts["prefix_kv_reads"],
        "prefix_read_reduction": round(
            before_counts["prefix_kv_reads"] / max(after_counts["prefix_kv_reads"], 1), 3
        ),
        "expected_tokens_best_chain": round(packed.expected_best_chain_tokens(), 4),
        "expected_tokens_packed_tree": round(packed.expected_tree_tokens(), 4),
        "before_median_ms": round(med_before, 4),
        "after_median_ms": round(med_after, 4),
        "speedup": round(med_before / med_after, 3) if med_after > 0 else None,
        "max_abs_diff": max_abs_diff,
        "parity_ok": max_abs_diff < 1e-4,
    }


def bench_shared_prefix_batch(
    *,
    batch_size: int = 4,
    prefix_len: int = 1024,
    n_heads: int = 8,
    head_dim: int = 128,
    depth: int = 4,
    branch_width: int = 3,
    max_nodes: int = 16,
    reps: int = 4,
    seed: int = 19,
) -> dict[str, Any]:
    """Matched ABBA benchmark: B serial-chain requests vs ONE packed shared-prefix batch."""
    reqs = [
        (
            _synthetic_branching_tree(
                depth=depth, branch_width=branch_width, max_nodes=max_nodes, seed=seed + b
            ),
            40 + b,
            prefix_len,
        )
        for b in range(batch_size)
    ]
    batch = pack_draft_tree_batch(reqs)
    total = batch.total_rows

    rng = np.random.default_rng(seed + 100)
    q_all = rng.standard_normal((n_heads, total, head_dim), dtype=np.float32) * 0.1
    k_all = rng.standard_normal((n_heads, total, head_dim), dtype=np.float32) * 0.1
    v_all = rng.standard_normal((n_heads, total, head_dim), dtype=np.float32) * 0.1
    kp = rng.standard_normal((n_heads, prefix_len, head_dim), dtype=np.float32) * 0.1
    vp = rng.standard_normal((n_heads, prefix_len, head_dim), dtype=np.float32) * 0.1

    def _run_serial(counter: dict[str, int] | None = None):
        parts = []
        for req_idx, local in enumerate(batch.local_trees):
            s = batch.slot_offsets[req_idx]
            e = batch.slot_offsets[req_idx + 1]
            parts.append(
                serial_chain_attention(
                    q_all[:, s:e, :],
                    k_all[:, s:e, :],
                    v_all[:, s:e, :],
                    kp,
                    vp,
                    local,
                    read_counter=counter,
                )
            )
        return np.concatenate(parts, axis=1)

    batch_mask = build_batch_attention_mask(batch, additive=False)
    before_counts: dict[str, int] = {}
    after_counts: dict[str, int] = {}
    ref_out = _run_serial(before_counts)
    opt_out = packed_batch_tree_attention(
        q_all, k_all, v_all, kp, vp, batch, batch_mask=batch_mask, read_counter=after_counts
    )
    max_abs_diff = float(np.max(np.abs(ref_out - opt_out)))
    if max_abs_diff >= 1e-4:
        raise AssertionError(f"batched tree attention parity mismatch: max_abs_diff={max_abs_diff}")

    before_ms: list[float] = []
    after_ms: list[float] = []
    with _single_thread_blas():
        for rep in range(reps):
            order = ("A", "B", "B", "A") if rep % 2 == 0 else ("B", "A", "A", "B")
            for arm in order:
                t0 = time.perf_counter()
                if arm == "A":
                    _run_serial()
                    before_ms.append((time.perf_counter() - t0) * 1e3)
                else:
                    packed_batch_tree_attention(q_all, k_all, v_all, kp, vp, batch, batch_mask=batch_mask)
                    after_ms.append((time.perf_counter() - t0) * 1e3)

    med_before = statistics.median(before_ms)
    med_after = statistics.median(after_ms)
    return {
        "mode": "shared_prefix_batch",
        "batch_size": batch_size,
        "prefix_len": prefix_len,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "packed_rows": batch.total_rows,
        "unpacked_chain_rows": batch.unpacked_chain_rows,
        "row_reduction_ratio": round(batch.row_reduction_ratio, 3),
        "prefix_kv_reads_before": before_counts["prefix_kv_reads"],
        "prefix_kv_reads_after": after_counts["prefix_kv_reads"],
        "prefix_read_reduction": round(
            before_counts["prefix_kv_reads"] / max(after_counts["prefix_kv_reads"], 1), 3
        ),
        "before_median_ms": round(med_before, 4),
        "after_median_ms": round(med_after, 4),
        "speedup": round(med_before / med_after, 3) if med_after > 0 else None,
        "max_abs_diff": max_abs_diff,
        "parity_ok": max_abs_diff < 1e-4,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="Run compact CI-friendly benchmark sizes.")
    ap.add_argument("--json", action="store_true", help="Emit JSON output.")
    ap.add_argument("--reps", type=int, default=None, help="ABBA pair repetitions.")
    args = ap.parse_args(argv)

    if args.quick:
        reps = args.reps or 3
        results = [
            bench_single_tree(prefix_len=512, n_heads=4, head_dim=64, max_nodes=18, reps=reps),
            bench_shared_prefix_batch(
                batch_size=4, prefix_len=512, n_heads=4, head_dim=64, max_nodes=12, reps=reps
            ),
        ]
    else:
        reps = args.reps or 6
        results = [
            bench_single_tree(prefix_len=1024, n_heads=8, head_dim=128, max_nodes=24, reps=reps),
            bench_single_tree(prefix_len=2048, n_heads=8, head_dim=128, max_nodes=24, reps=reps),
            bench_shared_prefix_batch(
                batch_size=4, prefix_len=1024, n_heads=8, head_dim=128, max_nodes=16, reps=reps
            ),
        ]

    if args.json:
        print(json.dumps({"results": results}, indent=2))
    else:
        for r in results:
            print(
                f"{r['mode']:20s} pre={r['prefix_len']:4d} rows={r['unpacked_chain_rows']:3d}->{r['packed_rows']:2d} "
                f"({r['row_reduction_ratio']:.2f}x) kv_reads={r['prefix_kv_reads_before']:2d}->{r['prefix_kv_reads_after']} "
                f"before={r['before_median_ms']:.3f}ms after={r['after_median_ms']:.3f}ms "
                f"speedup={r['speedup']:.2f}x max_diff={r['max_abs_diff']:.2e}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
