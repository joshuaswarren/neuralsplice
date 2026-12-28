"""Python mirror of layer-splice/native/ls_llama_kv.h.

Estimates KV-cache bytes and the parked-root snapshot budget so `splice up`
can auto-detect when symmetric q8_0 INT8 KV is what lets a large-prefix
(240K-class) LSP1_ROOT_SNAP image fit the worker's admission limit.
Keep the formulas in sync with ls_llama_kv_plane_bytes and
ls_llama_host_root_limit.
"""

from __future__ import annotations

import os

# LS_LLAMA_DEFAULT_ROOT_CAP: 8 GiB ceiling for one parked-root snapshot.
ROOT_SNAPSHOT_CAP = 8 << 30

# ggml type -> (block_size, type_size); block_size 1 rows are plain elements.
_KV_ROWS = {
    "f32": (1, 4),
    "f16": (1, 2),
    "bf16": (1, 2),
    "q8_0": (32, 34),
    "q5_1": (32, 24),
    "q5_0": (32, 22),
    "q4_1": (32, 20),
    "q4_0": (32, 18),
}


def plane_bytes(n_attn_layers: int, n_kv_heads: int, head_dim: int, n_ctx: int, kind: str) -> int:
    """Exact GGML tensor bytes for one K or V plane; 0 on invalid geometry."""
    if min(n_attn_layers, n_kv_heads, head_dim, n_ctx) <= 0 or kind not in _KV_ROWS:
        return 0
    blck, type_sz = _KV_ROWS[kind]
    if blck > 1 and head_dim % blck:
        return 0
    return n_attn_layers * n_kv_heads * n_ctx * (head_dim // blck) * type_sz


def kv_total_bytes(p, n_ctx: int, kind_k: str = "f16", kind_v: str = "f16") -> int:
    """Parked K/V, indexer and fixed state bytes; 0 for incomplete geometry."""
    n_attn = getattr(p, "attention_layers", 0) or getattr(p, "n_layers", 0)
    n_kv = getattr(p, "n_kv", 0)
    hd_k = getattr(p, "head_dim", 0)
    hd_v = getattr(p, "head_dim_v", 0) or hd_k
    kb = plane_bytes(n_attn, n_kv, hd_k, n_ctx, kind_k)
    vb = plane_bytes(n_attn, n_kv, hd_v, n_ctx, kind_v)
    if not kb or not vb:
        return 0
    index = getattr(p, "indexer_kv", 0)
    ib = plane_bytes(n_attn, 1, index // n_attn, n_ctx, kind_k) if index else 0
    if index and not ib:
        return 0
    return kb + vb + ib + getattr(p, "recurrent_bytes", 0)


# Strata Q4Lite KV pool layout (mirror of native/ls_q4_kv.h): K and V are
# paged in 4-token cells. fp16 stores 2 raw bytes per element; int8 stores
# one quant byte per element plus one fp16 scale per 64 elements.
_STRATA_PAGE = 4


def strata_per_cell_bytes(n_kv_heads: int, head_dim: int, fmt: str) -> int:
    """K+V bytes for one position in one attention layer (ls_q4_kv_per_cell_bytes)."""
    if min(n_kv_heads, head_dim) <= 0:
        return 0
    if fmt == "fp16":
        return 2 * n_kv_heads * head_dim * 2
    if fmt == "int8":
        if head_dim % 64:
            return 0
        scale = n_kv_heads * (head_dim // 64) * 2
        return 2 * n_kv_heads * head_dim + 2 * scale
    return 0


def strata_kv_pool_bytes(p, n_ctx: int, fmt: str) -> int:
    """Total KV pool bytes for a .strata profile at n_ctx (ls_q4_kv_pool_bytes).

    The KV geometry is the *cache* geometry, not the weight geometry:
    ``kv_layers``/``kv_head_dim`` (QSA is_full layers, 256-wide K/V) when
    the profile carries them, else the generic layer/head fields."""
    n_attn = (getattr(p, "kv_layers", 0) or getattr(p, "attention_layers", 0)
              or getattr(p, "n_layers", 0))
    n_kv = getattr(p, "n_kv", 0)
    head_dim = getattr(p, "kv_head_dim", 0) or getattr(p, "head_dim", 0)
    if min(n_attn, n_ctx) <= 0:
        return 0
    per_cell = strata_per_cell_bytes(n_kv, head_dim, fmt)
    if not per_cell:
        return 0
    pages = (n_ctx + _STRATA_PAGE - 1) // _STRATA_PAGE
    return n_attn * pages * _STRATA_PAGE * per_cell


def host_root_limit(meminfo: str | None = None, fallback_limit: int = ROOT_SNAPSHOT_CAP) -> int:
    """Mirror of ls_llama_host_root_limit: host RAM ceiling for one parked-root
    snapshot. Preserves min(10 GiB, MemTotal / 4) for the OS and caps at
    ROOT_SNAPSHOT_CAP. LS_ROOT_MAX_BYTES wins, same as the worker."""
    env = os.environ.get("LS_ROOT_MAX_BYTES", "")
    if env:
        try:
            v = int(env)
        except ValueError:
            v = 0
        return v if v > 0 else 0
    if meminfo is None:
        try:
            with open("/proc/meminfo") as f:
                meminfo = f.read()
        except OSError:
            meminfo = ""
    avail_kb = total_kb = 0
    has_avail = has_total = False
    for line in meminfo.splitlines():
        parts = line.split()
        if len(parts) != 3 or parts[2] != "kB":
            continue
        try:
            val = int(parts[1])
        except ValueError:
            continue
        if parts[0] == "MemAvailable:":
            avail_kb, has_avail = val, True
        elif parts[0] == "MemTotal:":
            total_kb, has_total = val, True
    if not has_avail:
        return min(fallback_limit, ROOT_SNAPSHOT_CAP)
    avail = avail_kb * 1024
    budget = avail // 2
    if has_total:
        total = total_kb * 1024
        floor_keep = min(10 << 30, total // 4)
        above_floor = avail - floor_keep if avail > floor_keep else 0
        budget = min(budget, above_floor)
    return min(budget, ROOT_SNAPSHOT_CAP)
