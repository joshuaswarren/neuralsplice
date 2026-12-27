"""Local Tier-2 LiteRT-LM placement, not an HTTP engine or a Conductor worker.

https://huggingface.co/KamilPyc/gemma-4-E4B-it-coreai reports these numbers
on an M4 Pro with the embedded assistant enabled. They are not EngineCosts,
a NeuralSplice managed-decode receipt, or a reason to start another drafter.
"""

from __future__ import annotations

import hashlib
import platform
import shutil
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from hccomposer.drafters import cache_root
from hccomposer.hardware import HostInventory
from hccomposer.planner import Request

MODEL = "KamilPyc/gemma-4-E4B-it-coreai"
FILENAME = "gemma-4-E4B-it_coreai_8k_vision.litertlm"
SHA256 = "3862afc9a59a1e826a26548f4af3bf245a054be44bf59b27b6e1c68ec3c5e3e9"
CONTEXT = 8192
ANE_BYTES = 3_000_000_000  # decimal GB, decoder and assistant together, not the 4 GB file size
PROFILE = {
    "tier": 2,
    "model": MODEL,
    "context_tokens": CONTEXT,
    "drafter": "google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant",
    "co_packed": True,
    "ane_bytes": ANE_BYTES,
    "upstream_m4_pro": {"decode_tok_s": 35, "prefill_tok_s": 1530},
}


@dataclass(frozen=True)
class Backend:
    """A local candidate, not evidence that the runtime actually executed on ANE."""

    runtime: str
    pack: str


def _find_pack(pack: Path | None) -> Path:
    if pack is not None:
        candidates = [pack / FILENAME if pack.is_dir() else pack]
    else:
        snapshots = cache_root() / ("models--" + MODEL.replace("/", "--")) / "snapshots"
        candidates = sorted(snapshots.glob(f"*/{FILENAME}"))
    # A filename alone cannot establish that this build contains the assistant.
    # Stream the digest only during explicit discovery, never on the request path.
    mismatch = False
    for path in candidates:
        if not path.is_file():
            continue
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() == SHA256:
                return path.absolute()
        mismatch = True
    raise ValueError(f"{FILENAME}: " + ("SHA-256 mismatch" if mismatch else "local pack not found"))


def discover(host: HostInventory, pack: Path | None = None) -> Backend:
    """Check the local Apple runtime and the pinned pack without loading weights or contacting the Hub."""
    if host.os != "darwin" or host.machine != "arm64" or not any(
        a.kind == "npu" and a.vendor == "apple" for a in host.accelerators
    ):
        raise ValueError("requires Apple silicon with an Apple Neural Engine")
    # HostInventory.os_release is the Darwin kernel version, not the macOS product version.
    major = platform.mac_ver()[0].partition(".")[0]
    if not major.isdecimal() or int(major) < 27:
        raise ValueError("requires macOS 27 or newer")
    runtime = shutil.which("litert-lm")
    if not runtime:
        raise ValueError("litert-lm not found on PATH")
    try:
        metadata.version("ai-edge-litert-sdk-apple-coreai-nightly")
    except metadata.PackageNotFoundError:
        raise ValueError("missing ai-edge-litert-sdk-apple-coreai-nightly") from None
    return Backend(runtime, str(_find_pack(pack)))


@dataclass(frozen=True)
class Budget:
    free_bytes: int | None
    gpu_reserve_bytes: int
    ane_bytes: int
    remaining_bytes: int | None


def budget(backend: Backend | None, free_bytes: int | None, gpu_reserve_bytes: int = 0) -> Budget:
    """Plan one load against *currently free* unified memory.

    Reserve additional GPU work (vision or a primary model) first. Already
    resident GPU models are reflected in free_bytes. The ANE occupies no GPU
    execution slots but its working set is not a separate physical memory pool.
    """
    if type(gpu_reserve_bytes) is not int or gpu_reserve_bytes < 0:
        raise ValueError("GPU reserve must be a nonnegative byte count")
    if free_bytes is None:
        return Budget(None, gpu_reserve_bytes, 0, None)
    if type(free_bytes) is not int or free_bytes < 0:
        raise ValueError("free memory must be a nonnegative byte count")
    room = free_bytes - gpu_reserve_bytes
    if room < 0:
        raise ValueError("GPU reserve exceeds free memory")
    ane = ANE_BYTES if backend is not None and room >= ANE_BYTES else 0
    return Budget(free_bytes, gpu_reserve_bytes, ane, room - ane)


@dataclass(frozen=True)
class Route:
    model: str
    decoder: str
    vision_encoder: str | None
    reason: str
    litert_argv: tuple[str, ...] = ()


def route(
    backend: Backend | None,
    memory: Budget,
    request: Request,
    *,
    gpu_available: bool,
    model: str = "auto",
    vision: bool = False,
) -> Route:
    """Select placement, not a GPU engine or a parity bypass.

    Only auto may fall back to a different model. An explicit primary (e.g.
    35B or 12B) stays on GPU even when the small decoder can co-reside.
    Include image tokens in request.prompt_tokens for multimodal requests.
    """
    if not model.strip():
        raise ValueError("model must not be empty")
    if memory.gpu_reserve_bytes and memory.free_bytes is None:
        raise ValueError("cannot verify GPU reserve without free memory")
    if (vision or memory.gpu_reserve_bytes) and not gpu_available:
        raise ValueError("GPU required for vision or a GPU reservation")
    encoder = "gpu" if vision else None
    if model not in ("auto", MODEL):
        reason = "explicit primary model"
    elif request.prompt_tokens + request.output_tokens > CONTEXT:
        reason = "request exceeds the Tier-2 context"
    elif backend is None:
        reason = "Tier-2 backend unavailable"
    elif not memory.ane_bytes:
        reason = "unknown or insufficient unified memory for Tier-2"
    else:
        return Route(
            MODEL, "ane", encoder, "Tier-2 with co-packed q4_0 assistant",
            (backend.runtime, "run", backend.pack, "--backend=npu", "--vision-backend=gpu",
             "--speculative-decoding=on", f"--max-num-tokens={CONTEXT}"),
        )
    if model == MODEL or not gpu_available:
        raise ValueError(f"no eligible route: {reason}")
    return Route(model, "gpu", encoder, reason)
