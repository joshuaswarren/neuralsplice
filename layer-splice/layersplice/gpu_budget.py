"""VRAM-aware --n-gpu-layers budgeting for llama.cpp-family workers.

A 24 GB card cannot hold a 240K-context IQ4_XS trunk plus a DFlash2/MTP
drafter plus the KV cache plus compute headroom at full offload: llama.cpp
then dies in cudaMalloc (or the worker SIGSEGVs) mid-run instead of at a
predictable launch. This module sizes the offload so that

    weights_on_gpu(ngl) + KV_on_gpu(ngl, n_ctx, kv_k, kv_v)
        <= vram_total - vram_used_by_others - draft_model_bytes - HEADROOM

where HEADROOM is ~2 GiB of compute/activation/fragmentation slack. When no
VRAM figure is knowable (no nvidia-smi, unified memory, CPU-only hosts)
layers_for() returns None and callers keep their legacy value.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from . import llama_kv

# Compute buffers, the verify ring, CUDA graphs and allocator slack. The
# wiktor RTX 3090 retest peaked at 22.9 GiB of 24 GiB before the snapshot
# staging pushed it over — 2 GiB is the observed-safe margin.
HEADROOM_BYTES = 2 << 30
# The "240K" context: the longest prefix a 24 GB card is asked to hold.
CONTEXT_240K = 245760

# Bytes per stored element for each --cache-type-* value llama.cpp accepts
# (ggml block formats: q4_0 18B/32, q4_1 20B/32, q5_0 22B/32, q5_1 24B/32,
# q8_0 34B/32).
KV_ELEM_BYTES = {
    "f16": 2.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "f32": 4.0,
    "int8": 1.0,
    "q8_0": 34.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "q5_0": 22.0 / 32.0,
    "q5_1": 24.0 / 32.0,
}

_MIB = 1024 * 1024


def _env_vram_bytes() -> int:
    try:
        return max(0, int(os.environ.get("LS_GPU_VRAM_BYTES", "").strip() or 0))
    except ValueError:
        return 0


def _smi_mib(*fields: str) -> list[list[int | None]]:
    """These nvidia-smi memory fields for each GPU, None where it cannot say; empty without a usable nvidia-smi."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        out = subprocess.run(
            [smi, f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return []
    gpus = [[cell.strip().split(".")[0] for cell in line.split(",")] for line in out.stdout.strip().splitlines()]
    if any(len(gpu) != len(fields) for gpu in gpus):
        return []  # an error message, not a table
    return [[int(mib) if mib.isdecimal() else None for mib in gpu] for gpu in gpus]


def probe_vram_bytes() -> int | None:
    """The primary GPU's dedicated memory that no other process holds, or None when unknown. A full card is 0.

    Order: LS_GPU_VRAM_BYTES (test/operator override), nvidia-smi GPU0,
    then the roomiest amdgpu/xe sysfs pool. A confirmed APU reservation is
    excluded: it is beside unified memory, not a dedicated card's pool.

    Total minus used, not nvidia-smi's memory.free: that also leaves out what
    the driver reserves, and HEADROOM_BYTES was measured against the total.
    """
    if env := _env_vram_bytes():
        return env
    # One query: a second one for the used memory could fail and make a busy card look empty.
    gpus = _smi_mib("memory.total", "memory.used")
    if gpus and gpus[0][0] and gpus[0][1] is not None:
        total, used = gpus[0]
        return max(0, total - used) * _MIB
    root = Path("/sys/class/drm")
    if not root.is_dir():
        return None
    return _sysfs_vram_bytes(root, free=True)


def probe_free_vram_bytes() -> int | None:
    """Dedicated GPU memory nobody is using right now, or None when unknown.

    With several NVIDIA GPUs this is the fullest one's: CUDA may number them
    differently from nvidia-smi, so the worker could land on any of them.
    """
    if env := _env_vram_bytes():
        return env
    gpus = _smi_mib("memory.free")
    if gpus and [None] not in gpus:
        return min(gpus)[0] * _MIB
    return _sysfs_vram_bytes(Path("/sys/class/drm"), free=True)


def probe_unified_memory(compatible: Path = Path("/proc/device-tree/compatible"),
                         meminfo: Path = Path("/proc/meminfo")) -> str | None:
    """/proc/meminfo on Apple Silicon Linux, where the GPU has no memory of
    its own and the VRAM probes above come back empty; else None."""
    try:
        if not any(c.startswith(b"apple,") for c in compatible.read_bytes().split(b"\0")):
            return None
        return meminfo.read_text()
    except OSError:
        return None


def _amdgpu_apu_reservation(device: Path) -> bool:
    """This device's BIOS reservation beside unified memory, or False when unknown."""
    try:
        if (device / "driver").resolve().name != "amdgpu":
            return False
        uma = device / "uma"
        # amdgpu_uma_sysfs_init creates this group only for an APU with
        # firmware support. Old kernels use the confirmed identity below.
        if (uma / "carveout_options").is_file() and (uma / "carveout").is_file():
            return True
        if ((device / "vendor").read_text().strip() != "0x1002"
                or (device / "device").read_text().strip() != "0x1586"):
            return False
        gc = device / "ip_discovery" / "die" / "0" / "GC" / "0"
        return [int((gc / field).read_text().strip())
                for field in ("major", "minor", "revision")] == [11, 5, 1]
    except (OSError, ValueError):
        return False


def _sysfs_vram_bytes(root, free: bool = False) -> int | None:
    """Largest mem_info_vram_total under a DRM sysfs root, or None. With
    `free`, what that same card has left: 0 when it is full.

    Linux exposes the VRAM pool at cardN/device/mem_info_vram_total for
    both amdgpu and xe; the amdgpu*/xe* vendor symlinks are a fallback.
    """
    devices = list(root.glob("card[0-9]*/device"))
    for vendor in ("amdgpu", "xe"):
        devices += list(root.glob(f"{vendor}*/device"))
    best = (0, 0)
    seen = set()
    for device in devices:
        key = os.path.realpath(device)
        if key in seen:
            continue
        seen.add(key)
        if _amdgpu_apu_reservation(device):
            continue
        try:
            total = int((device / "mem_info_vram_total").read_text().strip())
            used = int((device / "mem_info_vram_used").read_text().strip()) if free else 0
        except (OSError, ValueError):
            continue
        best = max(best, (total, max(0, total - used)))
    return best[1 if free else 0] if best[0] else None


def split_files(path: str | os.PathLike[str]) -> list[str]:
    """Every file of the GGUF at `path`: the whole set when it is named as the first of one.

    llama-gguf-split cuts a large model into NAME-00001-of-0000N.gguf and so on. llama.cpp is
    given the first and loads the rest from beside it, so `path` alone understates the model.
    """
    path = os.fspath(path)
    first = re.search(r"-00001-of-([0-9]{5})\.gguf\Z", path)
    if not first:
        return [path]
    count = max(1, int(first[1]))
    return [f"{path[:first.start()]}-{i:05d}-of-{first[1]}.gguf" for i in range(1, count + 1)]


def file_size(path: str | os.PathLike[str] | None) -> int:
    """Bytes of a draft/model, every file of a split one; 0 when absent or unknown."""
    if not path:
        return 0
    try:
        return sum(os.path.getsize(f) for f in split_files(path) if os.path.exists(f))
    except (OSError, TypeError, ValueError):
        return 0


def _kv_elem(kind: str) -> float:
    """Stored bytes per KV element; unknown kinds budget as f16 (safe)."""
    return KV_ELEM_BYTES.get((kind or "").strip().lower(), 2.0)


def kv_layer_count(p) -> int:
    """Layers that carry a per-token KV cache at n_ctx depth.

    attention_layers + sliding_layers when the profile knows the hybrid
    layout (sliding windows are counted at full depth — conservative);
    recurrent layers hold fixed-size state, not per-ctx KV. Unknown layouts
    budget every layer as attention.
    """
    attn = getattr(p, "attention_layers", 0) or 0
    sliding = getattr(p, "sliding_layers", 0) or 0
    if attn or sliding:
        return attn + sliding
    return getattr(p, "n_layers", 0) or 0


def _kv_per_token_layer(p, kv_k: str, kv_v: str) -> int:
    """KV bytes per token per KV-bearing layer: K and V planes can carry
    different head dims (head_dim_v), each at its own element size."""
    n_kv = getattr(p, "n_kv", 0) or 0
    head_dim = getattr(p, "head_dim", 0) or 0
    head_dim_v = getattr(p, "head_dim_v", 0) or head_dim
    if min(n_kv, head_dim, head_dim_v) <= 0:
        return 0
    return int(n_kv * (head_dim * _kv_elem(kv_k)
                     + head_dim_v * _kv_elem(kv_v)))


def kv_ctx_bytes(p, n_ctx: int, kv_k: str = "f16", kv_v: str = "f16") -> int:
    """GPU KV bytes for `n_ctx` tokens across all KV-bearing layers, K+V.

    An MLA latent cache (GLM-5.4) is one plane at the K type. Its later loop passes keep only
    `loop_window` tokens each, and its indexer keys are cached next to it."""
    if latent := getattr(p, "latent_kv", 0):
        # Budget the FIRST loop pass: every KV-bearing layer holds up to
        # n_ctx tokens before any window eviction. The steady-state window
        # shape (physical * n_ctx + later * loop_window) is smaller and is
        # only reached after the first pass; sizing the launch on it lets a
        # first pass that needs 13.4 GiB onto a card with 1.8 GiB free
        # (probe-proven). The window shape undercounts by n_layers-n_phys
        # full-depth planes.
        cells = (getattr(p, "n_layers", 0) or 0) * n_ctx * latent
        return int((cells + n_ctx * getattr(p, "indexer_kv", 0)) * _kv_elem(kv_k))
    per_token_layer = _kv_per_token_layer(p, kv_k, kv_v)
    if per_token_layer <= 0:
        return 0
    index = getattr(p, "indexer_kv", 0) * _kv_elem(kv_k)
    return int(n_ctx * (kv_layer_count(p) * per_token_layer + index))


def snapshot_bytes(p, n_ctx: int, kv_k: str = "f16", kv_v: str = "f16") -> int:
    """One sequence's cache payload: token planes plus fixed recurrent state."""
    return kv_ctx_bytes(p, n_ctx, kv_k, kv_v) + getattr(p, "recurrent_bytes", 0)


def _layer_geometry(p) -> tuple[float, float]:
    """(per-layer weight bytes, non-layer weight bytes) estimated from the
    GGUF size and parameter count. Embedding + output head are the
    non-layer share (~2*vocab*hidden params, untied worst case); they stay
    on CPU for any partial offload and only reach the GPU at full offload,
    which gpu_bytes_for() models via the size_bytes branch."""
    size = float(getattr(p, "size_bytes", 0) or 0)
    n_layers = getattr(p, "n_layers", 0) or 0
    params_b = float(getattr(p, "params_total", 0.0) or 0.0)
    vocab = getattr(p, "vocab", 0) or 0
    hidden = getattr(p, "hidden", 0) or 0
    if size <= 0 or n_layers <= 0:
        return 0.0, 0.0
    if params_b > 0:
        bytes_per_param = size / (params_b * 1e9)
        fixed_params = min(2.0 * vocab * hidden, params_b * 1e9)
        fixed = fixed_params * bytes_per_param
        fixed = min(fixed, size * 0.5)
        per_layer = max(0.0, (size - fixed) / n_layers)
        return per_layer, fixed
    # No parameter estimate: assume a uniform per-layer split; the
    # non-layer share is unknowable, so keep it inside the per-layer rate
    # (slight overestimate of GPU bytes at partial offload — safe).
    return size / n_layers, 0.0


def gpu_bytes_for(p, ngl: int, n_ctx: int,
                  kv_k: str = "f16", kv_v: str = "f16") -> int:
    """Estimated device bytes for `ngl` offloaded layers of `p`."""
    n_layers = getattr(p, "n_layers", 0) or 0
    if n_layers <= 0 or ngl <= 0:
        return 0
    if ngl >= n_layers:
        return int(getattr(p, "size_bytes", 0) or 0) + snapshot_bytes(p, n_ctx, kv_k, kv_v)
    layer_bytes = getattr(p, "layer_bytes", ())
    weights = sum(layer_bytes[-ngl:]) if layer_bytes else _layer_geometry(p)[0] * ngl
    if getattr(p, "latent_kv", 0):
        kv = kv_ctx_bytes(p, n_ctx, kv_k, kv_v) * min(ngl, n_layers) // n_layers
        return int(weights) + kv
    if mask := getattr(p, "attention_mask", ()):
        # llama.cpp offloads a suffix. DSA follows the attention blocks,
        # fixed state follows the GDP blocks; neither follows average BPW.
        attn = sum(mask[-ngl:])
        kv = kv_ctx_bytes(p, n_ctx, kv_k, kv_v) * attn // p.attention_layers
        state = p.recurrent_bytes * (ngl - attn) // p.recurrent_layers
        return int(weights) + kv + state
    kv_layers = min(ngl, kv_layer_count(p))
    per_token_layer = _kv_per_token_layer(p, kv_k, kv_v)
    kv = int(kv_layers * n_ctx * per_token_layer) if per_token_layer > 0 else 0
    return int(weights) + kv


def _largest_context(p, fits, *, floor: int, cap: int, kv_k: str, kv_v: str) -> int:
    """Largest context `fits` accepts, walking down from min(cap, trained
    length) by halves plus the 240K step; else `floor`.

    An unknown KV size also gives the floor: a context is only raised on
    numbers. Looped trunks keep a cache per pass, which kv_ctx_bytes() does
    not count.
    """
    n_ctx = min(cap, getattr(p, "context_length", 0) or 0)
    if kv_ctx_bytes(p, 1, kv_k, kv_v) <= 0 or getattr(p, "is_looped", False):
        return floor
    while n_ctx > floor:
        if fits(n_ctx):
            return n_ctx
        # Halving alone sends a card that holds 240K but not 256K to 128K.
        if n_ctx > CONTEXT_240K > max(floor, n_ctx // 2) and fits(CONTEXT_240K):
            return CONTEXT_240K
        n_ctx //= 2
    return floor


def context_for(p, *, free_bytes: int, floor: int, cap: int,
                kv_k: str = "f16", kv_v: str = "f16") -> int:
    """The largest context whose full offload fits free_bytes of dedicated
    GPU memory with HEADROOM_BYTES to spare; else `floor`."""
    def fits(n_ctx: int) -> bool:
        return gpu_bytes_for(p, p.n_layers + 1, n_ctx, kv_k, kv_v) + HEADROOM_BYTES <= free_bytes

    return _largest_context(p, fits, floor=floor, cap=cap, kv_k=kv_k, kv_v=kv_v)


def split_context_for(p, *, vram_bytes: int, floor: int, cap: int,
                      kv_k: str = "f16", kv_v: str = "f16", draft_bytes: int = 0) -> int:
    """The largest context a partial offload can serve: weights and KV share
    `vram_bytes` at whatever offload depth layers_for() still funds.

    A model larger than the card has no full offload at any context, so
    context_for() floors it at the 8192 default even though the funded
    split -- the same budget the arm's --n-gpu-layers is sized with -- can
    hold far more context beside a shallower offload (issue #663: the
    zero-flag default start of the retested 32 GiB IQ4_XS artifact on a
    24 GiB RTX 3090 inherited 8192 and refused the 240K-token coding
    follow-up with exceed_context_size_error, while the explicit
    --n-ctx 262144 arms served it on the same card).
    """
    def fits(n_ctx: int) -> bool:
        return bool(layers_for(p, n_ctx=n_ctx, kv_k=kv_k, kv_v=kv_v,
                               draft_bytes=draft_bytes, vram_bytes=vram_bytes))

    return _largest_context(p, fits, floor=floor, cap=cap, kv_k=kv_k, kv_v=kv_v)


def unified_context_for(p, *, meminfo: str, floor: int, cap: int,
                        kv_k: str = "f16", kv_v: str = "f16") -> int:
    """context_for() when GPU and host share one memory, from /proc/meminfo.

    A parked root is a second copy of the KV cache in that same memory, so
    the context must leave room for weights, live KV and a root of the whole
    context, and the worker (which sizes its root limit after loading) must
    still admit that root.
    """
    kb = {k: int(v) for k, v in re.findall(r"^(MemTotal|MemAvailable):\s+(\d+) kB$", meminfo, re.M)}
    total_kb, available = kb.get("MemTotal", 0), kb.get("MemAvailable", 0) << 10

    def fits(n_ctx: int) -> bool:
        left = available - gpu_bytes_for(p, p.n_layers + 1, n_ctx, kv_k, kv_v)
        root = snapshot_bytes(p, n_ctx, kv_k, kv_v)
        limit = llama_kv.host_root_limit(
            f"MemTotal: {total_kb} kB\nMemAvailable: {max(0, left) >> 10} kB\n")
        return root <= limit and root + HEADROOM_BYTES <= left

    return _largest_context(p, fits, floor=floor, cap=cap, kv_k=kv_k, kv_v=kv_v)


def layers_for(p, *, n_ctx: int, kv_k: str = "f16", kv_v: str = "f16",
               draft_bytes: int = 0, vram_bytes: int | None = None,
               headroom_bytes: int = HEADROOM_BYTES,
               ceiling: int | None = None) -> int | None:
    """Largest --n-gpu-layers that keeps the worker inside the VRAM budget.

    Returns None when budgeting does not apply (no VRAM figure, unusable
    profile, or nothing fits even at ngl=0 is still reported as 0 — a
    CPU-resident worker beats an OOM). `ceiling` defaults to the largest
    value the launch paths already emit (max(99, n_layers + 1)).
    """
    vram = vram_bytes if vram_bytes is not None else probe_vram_bytes()
    n_layers = getattr(p, "n_layers", 0) or 0
    if vram is None or n_layers <= 0 or getattr(p, "size_bytes", 0) <= 0:
        return None
    # A probed-but-exhausted card is a known zero, not an absent probe:
    # callers keep the legacy full offload only on None.
    if vram <= 0:
        return 0
    if ceiling is None:
        ceiling = max(99, n_layers + 1)
    ceiling = max(0, min(ceiling, max(99, n_layers + 1)))
    budget = vram - int(draft_bytes or 0) - int(headroom_bytes)
    if budget <= 0:
        return 0
    # gpu_bytes_for is non-decreasing in ngl; scan down from the ceiling.
    for ngl in range(ceiling, -1, -1):
        if gpu_bytes_for(p, ngl, n_ctx, kv_k, kv_v) <= budget:
            return ngl
    return 0
