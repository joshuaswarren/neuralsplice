"""Hardware-aware engine recommendations.

`probe_host` names the silicon; the matrix below names the engines our
receipts, Tier-1 smoke CI and upstream-published measurements rank
fastest per (hardware class, model family) pair. `recommend` compares
that matrix against the engines discovery actually sees and reports
what would be materially faster — it never installs anything itself;
`splice engines install` is the explicit opt-in for that.

Evidence labels, most to least authoritative:

- "receipt"  — a parity/benchmark receipt in this repo
- "tier1"    — Tier-1 in layer-splice/ENGINE-MATRIX.md (live smoke CI)
- "upstream" — the engine's own published numbers; not our measurement
"""

from __future__ import annotations

import http.client
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from hccomposer.hardware import Accelerator, HostInventory

Evidence = Literal["receipt", "tier1", "upstream"]
Kind = Literal["brew", "pip", "winget", "manual"]

# The hint only names a number we stand behind: a quantified gain of at
# least this ratio in the matrix. Qualitative "faster" rows list under
# `engines recommend` but stay silent at startup.
MATERIAL_GAIN = 1.3

INSTALL_TIMEOUT_S = 900
PROBE_WAIT_S = 20.0


@dataclass(frozen=True)
class InstallSpec:
    """One engine's opt-in install path.

    kind="manual" prints pinned upstream steps and refuses to run them —
    there is no silent path. brew/pip steps run through the package
    manager, whose own integrity checks cover the payload; a future
    direct-download kind carries a pinned sha256 for the same reason.
    `launch` is the serve command the user runs afterwards; `verify_port`
    is where a self-started server answers for the re-profile probe.
    `platforms` names the `platform.system().lower()` values the automated
    commands actually support — None means portable. A host outside the
    set gets the manual path, not a confusing "brew: not found"."""

    kind: Kind
    commands: tuple[tuple[str, ...], ...] = ()
    manual_steps: tuple[str, ...] = ()
    launch: str = ""
    verify_port: int | None = None
    notes: str = ""
    platforms: tuple[str, ...] | None = None
    platform_specs: tuple[tuple[str, InstallSpec], ...] = ()


def resolve_install_spec(spec: InstallSpec, system: str | None = None) -> InstallSpec:
    """Return the OS-specific InstallSpec override when present, else `spec`."""
    os_name = (system or platform.system()).lower()
    for plat, override in spec.platform_specs:
        if plat == os_name:
            return override
    return spec


@dataclass(frozen=True)
class EngineInfo:
    family: str
    title: str
    license: str
    upstream: str
    install: InstallSpec | None
    model_families: tuple[str, ...]
    note: str = ""
    # The `platform.system().lower()` values the engine itself can serve
    # on — distinct from InstallSpec.platforms, which only names the
    # *automated* install path. An engine that cannot run on this OS at
    # all (vLLM/SGLang on Windows: upstream ships Linux wheels and WSL2
    # is a different host) must never be recommended, not merely flagged
    # non-installable. None means portable.
    runs_on: tuple[str, ...] | None = None


@dataclass(frozen=True)
class RankedEngine:
    family: str
    reason: str
    evidence: Evidence
    gain: float | None = None  # expected speedup vs the portable baseline
    gain_scope: str = ""       # what the number covers, e.g. "long-prompt prefill"
    # Evidence-backed host-RAM floor for the workload the row assumes —
    # e.g. the lossless DeepSeek-V4.1 pack is ~477 GB of weights, so the
    # row only makes sense where unified memory can hold it. None means
    # "any size the format allows"; unknown host RAM never gates.
    min_mem_gb: int | None = None
    # Evidence-backed discrete-VRAM floor for the workload the row
    # assumes, read from Accelerator.dedicated_memory_bytes — the serving
    # engines' batched-throughput gains need concurrent KV headroom a
    # small card does not have. None means "any size"; unknown VRAM never
    # gates, same honesty rule as min_mem_gb.
    min_vram_gb: int | None = None
    # GiB of GPU memory over the whole host, for a model that is served across several GPUs.
    min_total_gb: int | None = None
    # GPU instruction sets this engine's kernels are built for (see runs_on_isa); empty means any.
    isas: tuple[str, ...] = ()
    # Container image to serve from while the engine's released package lacks this model.
    image: str = ""


@dataclass(frozen=True)
class HwClass:
    cls: str            # apple-silicon, apple-silicon-linux, nvidia-cuda, ...
    chip: str           # human label: "Apple M4 Pro", "NVIDIA GB10 (sm_121)"
    accel_note: str = ""
    isa: str = ""       # what the GPU's driver reports: "sm_121", "gfx1201"; "" when it reports none


@dataclass(frozen=True)
class WeightFormat:
    """The weight format the target model actually ships on disk — the
    recommender reads this so a model's engine match is explained by its
    format, never guessed from the model id alone."""
    fmt: str            # ptq1-ternary, strata, mlx, gguf, safetensors, unknown
    note: str           # what was inspected, e.g. 'ptq1_0 tensor magic in weights.ptq1'
    source: str = ""    # the file/dir the verdict came from


@dataclass(frozen=True)
class FormatFit:
    """An engine that natively runs one weight format — outranks the
    generic matrix because the others cannot load the file at all.
    `hw` names the HwClass.cls values the engine actually runs on; None
    means portable. A fit that cannot run on this host's class is dropped
    before ranking — the same gate the per-class matrix applies."""
    family: str
    reason: str
    evidence: Evidence
    hw: tuple[str, ...] | None = None


# --------------------------------------------------------- weight format ---
# Order matters: check the exotic formats before the container formats a
# pack may also carry (a PTQ1_0 dir can hold a stray .safetensors config).

def _cfg_marker(head: str, key: str, value: str | None = None) -> bool:
    """Tolerant config.json key match: `"key": "value"` with any spacing —
    a minified HF config must classify the same as a pretty-printed one."""
    pat = rf'"{re.escape(key)}"\s*:\s*"{re.escape(value)}"' if value is not None \
        else rf'"{re.escape(key)}"\s*:'
    return re.search(pat, head) is not None


def detect_weight_format(path: str | Path | None) -> WeightFormat:
    """Classify a model file/dir by the weight format it actually stores.

    Reads filenames and — for safetensors — the header metadata; never
    guesses from the model id. Returns fmt="unknown" when nothing on disk
    pins a format, so callers fall back to the model-family matrix."""
    if not path:
        return WeightFormat("unknown", "no model path given")
    p = Path(path)
    if not p.exists():
        return WeightFormat("unknown", f"model path not found: {p}")

    names = [f.name.lower() for f in p.iterdir()] if p.is_dir() else [p.name.lower()]

    # PrismML PTQ1_0 ternary / Bonsai: a .ptq1* weight or a bonsai/ptq
    # marker inside config.json — only the PrismML fork decodes it.
    if any("ptq1" in n or "ptq_1" in n for n in names):
        return WeightFormat("ptq1-ternary", "PTQ1_0 ternary weight file on disk",
                            str(p))
    # PQ2_0 is the fork's other private weight type, shipped as *-PQ2_0.gguf,
    # so it has to be matched before the generic GGUF rule below.
    if any("pq2_0" in n for n in names):
        return WeightFormat("ptq1-ternary", "PrismML PQ2_0 weight file on disk",
                            str(p))
    cfg = p / "config.json" if p.is_dir() else (p if p.name == "config.json" else None)
    if cfg is not None and cfg.is_file():
        try:
            head = cfg.read_text(errors="replace")[:1 << 16].lower()
        except OSError:
            head = ""
        if ("ptq1" in head or "bonsai" in head
                or _cfg_marker(head, "quantization", "ternary")):
            return WeightFormat("ptq1-ternary",
                                "PTQ1_0/Bonsai marker in config.json", str(cfg))
        if _cfg_marker(head, "model_type", "strata") or "strata_checkpoint" in head:
            return WeightFormat("strata", "Strata checkpoint manifest in config.json",
                                str(cfg))

    # A sealed Sushi pack carries upstream's .sushi-pull.json manifest —
    # checked before the safetensors rules because packs hold safetensors
    # weights inside a layout only the Sushi runtime decodes.
    if any(n == ".sushi-pull.json" for n in names):
        return WeightFormat("sushi-stq", "sealed Sushi pack (.sushi-pull.json) on disk",
                            str(p))

    if any(n == "strata.json" or n == "checkpoint.strata" or n.endswith(".strata") for n in names):
        return WeightFormat("strata", "Strata checkpoint file on disk", str(p))

    if any(n.endswith(".gguf") for n in names):
        if any("iq4_xs" in n or "iq4-xs" in n for n in names):
            return WeightFormat("gguf", "GGUF container on disk (IQ4_XS; q8_0 INT8 KV auto-enabled)", str(p))
        return WeightFormat("gguf", "GGUF container on disk", str(p))

    if any(n.endswith(".safetensors") for n in names):
        # An MLX community pack ships weights + a model.safetensors.index
        # under an mlx-style dir; config.json names quant_method 'mlx'.
        if cfg is not None and cfg.is_file():
            try:
                head = cfg.read_text(errors="replace")[:1 << 16].lower()
            except OSError:
                head = ""
            if _cfg_marker(head, "quant_method", "mlx") or "mlx-" in (p.name.lower()):
                return WeightFormat("mlx", "safetensors with MLX pack markers", str(p))
        return WeightFormat("safetensors", "safetensors weights on disk", str(p))

    if p.is_dir() and (p / "weights.safetensors").exists():
        return WeightFormat("safetensors", "safetensors weights on disk", str(p))
    return WeightFormat("unknown", f"no recognizable weight format under {p}")


# A format the generic engines cannot load names its native runtime
# first — the match is explained by the format, not the model family.
_FORMAT_RANK: dict[str, tuple[FormatFit, ...]] = {
    "ptq1-ternary": (
        FormatFit(
            "prism",
            "PTQ1_0 ternary and PQ2_0 weights need the PrismML llama.cpp fork — stock "
            "llama.cpp/vLLM/SGLang cannot decode these formats; the fork "
            "also ships the built-in MTP the pack expects",
            "upstream",
        ),
        FormatFit(
            "tqllm",
            "C++ engine with TurboQuant/FITQ ternary decode on CUDA+Metal",
            "upstream",
            hw=("apple-silicon", "nvidia-cuda"),
        ),
    ),
    "strata": (
        FormatFit(
            "strata",
            "a Strata checkpoint runs only on the Strata launcher — its "
            "manifest + layer sharding is not a GGUF/safetensors layout",
            "tier1",
            hw=("nvidia-cuda",),
        ),
    ),
    "sushi-stq": (
        FormatFit(
            "sushi",
            "a sealed Sushi STQ/EXL3 pack runs only on the Sushi Cooler "
            "runtime — its pull manifest + pack layout is not GGUF/MLX",
            "upstream",
            hw=("apple-silicon",),
        ),
    ),
    "mlx": (
        FormatFit(
            "mlx-serve",
            "MLX-pack safetensors run natively on the Metal mlx-serve family plugins",
            "tier1",
            hw=("apple-silicon",),
        ),
        FormatFit(
            "omlx",
            "oMLX continuous-batches MLX packs on Apple Silicon Metal",
            "upstream",
            hw=("apple-silicon",),
        ),
    ),
    "gguf": (
        FormatFit(
            "llamacpp",
            "GGUF is llama.cpp's native container — zero-copy load, every backend",
            "tier1",
        ),
        FormatFit(
            "ik-llamacpp",
            "ik_llama.cpp is a llama.cpp fork that serves the same GGUF "
            "container with its own CUDA/CPU quant paths",
            "upstream",
        ),
    ),
    "safetensors": (
        FormatFit(
            "vllm",
            "safetensors is vLLM's native HF layout — paged serving on CUDA",
            "upstream",
            hw=("nvidia-cuda",),
        ),
        FormatFit(
            "sglang",
            "SGLang serves safetensors HF dirs with radix-cached batching",
            "tier1",
            hw=("nvidia-cuda",),
        ),
    ),
}


@dataclass(frozen=True)
class Recommendation:
    engine: str
    title: str
    model_family: str
    reason: str
    evidence: Evidence
    gain: float | None
    gain_scope: str
    installable: bool
    install_command: str


# ---------------------------------------------------------------- catalog ---

ENGINE_CATALOG: dict[str, EngineInfo] = {
    "llamacpp": EngineInfo(
        "llamacpp", "llama.cpp", "MIT", "ggml-org/llama.cpp",
        InstallSpec(
            kind="brew",
            commands=(("brew", "install", "llama.cpp"),),
            manual_steps=(
                "no packaged install on this OS — build upstream: git clone "
                "https://github.com/ggml-org/llama.cpp && cmake -B build && "
                "cmake --build build -j",
                "serve: ./build/bin/llama-server -m MODEL.gguf --port 8080",
            ),
            launch="llama-server -m MODEL.gguf --port 8080",
            verify_port=8080,
            notes="brew covers macOS and Linuxbrew; winget covers Windows; elsewhere build upstream",
            platforms=("darwin", "linux"),
            platform_specs=(
                ("windows", InstallSpec(
                    kind="winget",
                    commands=(("winget", "install", "--id", "ggml.llamacpp", "-e"),),
                    manual_steps=(
                        "install via winget: winget install --id ggml.llamacpp -e "
                        "(or download the official Windows release zip from "
                        "https://github.com/ggml-org/llama.cpp/releases)",
                        "serve: llama-server.exe -m MODEL.gguf --port 8080",
                    ),
                    launch="llama-server.exe -m MODEL.gguf --port 8080",
                    verify_port=8080,
                    notes="winget installs official ggml-org/llama.cpp binaries on Windows; "
                          "for managed LSP1 decode also build ls-worker-llamacpp.exe "
                          "(packaging/windows/build-worker-llamacpp.ps1)",
                    platforms=("windows",),
                )),
            ),
        ),
        ("*",), note="portable baseline on every backend",
    ),
    "ollama": EngineInfo(
        "ollama", "Ollama", "MIT", "ollama/ollama",
        InstallSpec(
            kind="brew",
            commands=(("brew", "install", "ollama"),),
            launch="ollama serve",
            verify_port=11434,
            manual_steps=(
                "Linux without Homebrew: https://ollama.com/install.sh — read it, "
                "then run it; Windows/macOS: the installers at https://ollama.com",
                "serve: ollama serve",
            ),
            notes="brew formula covers macOS and Linuxbrew; elsewhere "
                  "https://ollama.com/install.sh. `ollama pull MODEL` fetches "
                  "weights into Ollama's own store — it does not serve a GGUF path",
            platforms=("darwin", "linux"),
        ),
        ("*",),
        note="llama.cpp + MLX cores behind an OpenAI-compatible API on :11434",
    ),
    "ik-llamacpp": EngineInfo(
        "ik-llamacpp", "ik_llama.cpp", "MIT", "ikawrakow/ik_llama.cpp",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "git clone https://github.com/ikawrakow/ik_llama.cpp && cd ik_llama.cpp",
                "cmake -B build -DGGML_CUDA=ON && cmake --build build -j "
                "(CUDA; -DGGML_VULKAN=ON for Vulkan, or no flag for CPU)",
                "serve: ./build/bin/llama-server -m MODEL.gguf --port 8080",
            ),
            verify_port=8080,
        ),
        ("*",),
        note="llama.cpp fork focused on CPU/CUDA inference of GGUF quants "
             "(IQ/K-quants); its /props answers like llama.cpp",
    ),
    "omlx": EngineInfo(
        "omlx", "oMLX", "MIT", "jundot/omlx",
        InstallSpec(
            kind="brew",
            commands=(
                ("brew", "tap", "jundot/omlx", "https://github.com/jundot/omlx"),
                ("brew", "install", "jundot/omlx/omlx"),
            ),
            launch="omlx serve --model MODEL --port 8234",
            verify_port=8234,
            manual_steps=(
                "macOS only — the Homebrew tap (no custom kernels, which need full "
                "Xcode), the macOS app, or `make install` from source; see "
                "github.com/jundot/omlx",
                "serve: omlx serve --model MODEL --port 8234",
            ),
            notes="upstream ships no PyPI package: Homebrew (no custom kernels, "
                  "which need full Xcode), the macOS app, or `make install` from source",
            platforms=("darwin",),
        ),
        ("*",),
        note="continuous batching + paged SSD prefix cache, macOS Metal",
        runs_on=("darwin",),
    ),
    "omarchy-mlx": EngineInfo(
        "omarchy-mlx", "mlx-omarchy", "MIT", "mlx-omarchy",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "Apple Silicon on Linux (Arch or Omarchy, M1-class Mac or M2 Max): download "
                "https://raw.githubusercontent.com/joshuaswarren/omarchy-mlx/main/install.sh, read it, then run it "
                "(it checks the wheel against the release SHA256SUMS and needs Python 3.14 on aarch64)",
                "Other Vulkan 1.3 GPUs, a development path: git clone https://github.com/joshuaswarren/omarchy-mlx "
                "&& ./scripts/run-on-your-hardware.sh, then export MLX_OMARCHY_ALLOW_NON_APPLE=1",
                "check: mlx-omarchy-info; serve: mlx-omarchy-serve serve MODEL "
                "(`--help` shows the port; splice looks on :8080 and :8085); "
                "details: docs/INSTALL.md in the repository",
            ),
            verify_port=8085,
        ),
        ("*",), note="Vulkan/Honeykrisp + ANE-region paths on Asahi",
    ),
    "mlx-serve": EngineInfo(
        "mlx-serve", "mlx-serve", "MIT", "ddalcu/mlx-serve",
        InstallSpec(
            kind="brew",
            commands=(
                ("brew", "tap", "ddalcu/mlx-serve", "https://github.com/ddalcu/mlx-serve"),
                ("brew", "trust", "ddalcu/mlx-serve"),
                ("brew", "install", "mlx-serve"),
            ),
            launch="mlx-serve --model MODEL --serve --port 8080",
            verify_port=8080,
            manual_steps=(
                "brew formula covers macOS; Linux/Windows ship release binaries — "
                "see docs/building.md in github.com/ddalcu/mlx-serve",
                "serve: mlx-serve --model MODEL --serve --port 8080",
            ),
            notes="brew formula covers the macOS CLI server (`--cask mlx-serve` "
                  "for the app); Linux/Windows ship release binaries — see "
                  "docs/building.md upstream",
            platforms=("darwin",),
        ),
        ("qwen3", "qwen35", "qwen3-next", "qwen4exp", "deepseek_v41", "inkling"),
        note="Tier-1 native Metal; family plugin table serves the Qwen lines + "
             "DeepSeek-V4.1 (ddalcu lossless pack: FP4 experts, FP8 trunk, "
             "288 GB resident + 189 GB Engram streamed from internal SSD; 512 GB Mac). "
             "Inkling-2-Mini DFlash2 is capability-probed: delegation fires only "
             "when the server advertises native speculation (hccomposer.native_draft)",
    ),
    "sushi": EngineInfo(
        "sushi", "Sushi", "MIT", "beamivalice/sushi",
        InstallSpec(
            kind="brew",
            commands=(("brew", "install", "beamivalice/tap/sushi"),),
            launch="sushi serve --model PACK",
            verify_port=12345,
            manual_steps=(
                "Apple Silicon M1+, macOS 26.2+ only — the brew tap is the only "
                "packaged install; see github.com/beamivalice/sushi",
                "serve: sushi serve --model PACK",
            ),
            notes="Apple Silicon M1+, macOS 26.2+ only — the brew tap is the "
                  "only packaged install. `sushi pull <alias>` fetches STQ/EXL3 "
                  "packs into ~/.sushi/models; it does not serve GGUF or "
                  "safetensors",
            platforms=("darwin",),
        ),
        ("*",),
        note="Zig/Metal Sushi Cooler engine (mlx-serve fork) for low-bit STQ "
             "packs; OpenAI-compatible on :12345 — the sealed-pack format fit, "
             "not the model family, is what gates it",
        runs_on=("darwin",),
    ),
    "vllm": EngineInfo(
        "vllm", "vLLM", "Apache-2.0", "vllm-project/vllm",
        InstallSpec(
            kind="pip",
            commands=(("pipx", "install", "vllm"),),
            manual_steps=(
                "upstream ships Linux wheels only — on Windows use WSL2, on macOS "
                "use llama.cpp or oMLX; see github.com/vllm-project/vllm",
                "serve: vllm serve MODEL --port 8000",
            ),
            launch="vllm serve MODEL --port 8000",
            verify_port=8000,
            platforms=("linux",),
        ),
        ("*",), note="paged continuous batching; strongest CUDA serving path",
        # upstream ships Linux wheels only — WSL2 is a Linux guest, not
        # this host; never surface it on Windows or macOS.
        runs_on=("linux",),
    ),
    "sglang": EngineInfo(
        "sglang", "SGLang", "Apache-2.0", "sgl-project/sglang",
        InstallSpec(
            kind="pip",
            commands=(("pipx", "install", "sglang[all]"),),
            manual_steps=(
                "upstream targets Linux — on Windows use WSL2; see "
                "github.com/sgl-project/sglang",
                "serve: sglang serve --model-path MODEL --port 8000",
            ),
            launch="sglang serve --model-path MODEL --port 8000",
            verify_port=8000,
            platforms=("linux",),
        ),
        ("*",), note="radix-cached serving; Tier-1 CUDA adapter",
        runs_on=("linux",),
    ),
    "omarchy-ane": EngineInfo(
        "omarchy-ane", "omarchy-ane", "unverified", "omarchy-ane",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "ANE session stack: see engine installation documentation",
                "serve: ane-session --model MODEL --port 8100",
            ),
            verify_port=8100,
        ),
        ("qwen38",), note="ANE MLP assist, bit-exact parity on Asahi H13/T6001",
        runs_on=("linux",),
    ),
    "strata": EngineInfo(
        "strata", "Strata", "MIT", "Niko1221/Strata",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "Linux or Mac: download https://github.com/Niko1221/Strata/releases/latest/download/install.sh, "
                "read it, then run it with sh (upstream's documented install; source build: docs/SOURCE_INSTALL.md)",
                "strata launch   (prompts to download and start a model; `strata connect` shows the endpoint setup)",
            ),
            verify_port=8200,
        ),
        ("qwen4exp",), note="qwen4exp CUDA path, parity receipt on GB10",
        runs_on=("linux", "darwin"),
    ),
    "merlin": EngineInfo(
        "merlin", "Merlin", "Apache-2.0", "existential-birds/merlin",
        None, ("*",), note="target engine in flight — see docs/target-engine-merlin.md",
    ),
    "bare": EngineInfo(
        "bare", "BARE", "Apache-2.0", "thefullctx/bare-engine",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "clone github.com/thefullctx/bare-engine and build with cargo build --release",
                "serve: bare serve MODEL_DIR --fp8-dense --ssd-cache-dir ~/.cache/bare/ssd",
            ),
            verify_port=8080,
        ),
        ("*",),
        note="pure-Rust sm_121a runtime for GB10 (DGX Spark, Ascent GX10); "
             "upstream Qwen4-35B-A3B: 2,429 tok/s 32K cold prefill, 136.4 tok/s code decode",
        runs_on=("linux",),
    ),
    "tensorfold": EngineInfo(
        "tensorfold", "TensorFold", "Apache-2.0", "ashhart/TensorFold",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "macOS, Apple Silicon: brew install ashhart/tensorfold/tensorfold (`splice init --install` runs it)",
                "Linux (aarch64 or x86_64 NVIDIA, glibc 2.28+, driver R580+): the checksum-verified release archive in "
                "the README of github.com/ashhart/TensorFold; Linux AMD ROCm/HIP and Windows: its docs/quickstart.md",
                "serve: export TENSORFOLD_API_KEY=<any nonempty key> && tensorfold start "
                "(`tensorfold start --check` first picks a model that fits and asks before downloading it)",
            ),
            verify_port=8080,
        ),
        ("*",),
        note="Zig engine (v1.4.7+), Metal/CUDA/HIP/Vulkan kernels, OpenAI API on :8080 by default; supports "
             "--myelin / --myelin-day0 kernel synthesis, LBF11 lossless BF16 packing, native MTP/DFlash2, "
             "prefix caching, spec_arbiter, and auto_serve_tuner. NeuralSplice probes live capabilities and "
             "delegates native speculation/autotuning with zero conflict; its own supported-models table "
             "decides what runs where (`tensorfold models`). The in-repo LSP1 worker covers Qwen3.5 Metal "
             "partial execution and refuses drafts (no MTP head), so its speed under NeuralSplice is unmeasured",
    ),
    "tqllm": EngineInfo(
        "tqllm", "tqLLM", "Apache-2.0", "turbo-tan/tqllm",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "git clone https://github.com/turbo-tan/tqllm && cd tqllm",
                "cmake -B build -DTQLLM_BACKEND=auto && cmake --build build -j",
                "serve: tqllm serve --model MODEL --port 8500  (OpenAI-compatible)",
            ),
            verify_port=8500,
        ),
        ("qwen4", "inkling", "gemma", "nemotron-h"),
        note="C++ Metal+CUDA engine; TurboQuant + FITQ 1.0 quant formats",
    ),
    "plasm": EngineInfo(
        "plasm", "Plasm", "MIT", "powderluv/plasm",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "clone github.com/powderluv/plasm and build the bare-metal gfx1201/gfx1151 kernels (NASM toolchain, Linux /dev/kfd)",
                "serve: python3 -I shim/serve/plasm_openai.py --engine $E (OpenAI API on 127.0.0.1:18563)",
            ),
            verify_port=18563,
        ),
        ("qwen3", "qwen4"),
        note="self-evolving bare-metal + /dev/kfd engine for RDNA4 gfx1201 and Strix Halo gfx1151; "
             "PLL hot-swaps profiled kernels in <1 ms; upstream reports 462 tok/s EXL3-INT8 on R9700",
        runs_on=("linux",),
    ),
    "prism": EngineInfo(
        "prism", "PrismML llama.cpp", "MIT", "PrismML-Eng/llama.cpp",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "build the PrismML llama.cpp fork (prism-b12368+): "
                "git clone https://github.com/PrismML-Eng/llama.cpp && cd llama.cpp "
                "&& cmake -B build && cmake --build build -j",
                "serve: llama-server -m MODEL.PTQ1_0 --port 8080",
            ),
            verify_port=8080,
        ),
        ("*",),
        note="llama.cpp fork that executes PTQ1_0 ternary (Bonsai) weights + built-in MTP; "
             "stock llama.cpp cannot decode the 1.58-bit weight format. "
             "Measure Ternary-Bonsai-2.5-27B-PTQ1_0 with `splice mtp-bench URL`: "
             "one POST scores every draft row, and a non-batched reply is an error",
    ),
    "betelgeuse": EngineInfo(
        "betelgeuse", "Betelgeuse", "MIT", "Betelgeuse-AI/Betelgeuse",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "Linux x86-64, NVIDIA SM86 (Ampere) only for the published binary: "
                "download the release tarball from github.com/Betelgeuse-AI/Betelgeuse/releases "
                "(SHA256SUMS.txt ships alongside) or run its install.sh after reading it",
                "serve: betelgeuse serve MODEL --port 8080  (OpenAI-compatible + /betelgeuse dashboard; "
                "raw engine: bel-server -m MODEL.gguf ...)",
            ),
            verify_port=8080,
        ),
        ("qwen4exp", "qwen4", "inkling"),
        note="llama.cpp fork tuned for consumer GPUs: unified VMM expert bank, BasinKV "
             "host-backed NVFP4 KV, DFlash2 MXFP4 draft (sagittarius-a) for Qwen4-35B-A3B; "
             "release binary is SM86-only, other SKUs compile-only",
        runs_on=("linux",),
    ),
    "yasakani": EngineInfo(
        "yasakani", "YASAKANI", "Apache-2.0", "yasakani-dev/yasakani",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "Source build only — NeuralSplice never fetches the prebuilt Windows DLLs. "
                "git clone https://github.com/yasakani-dev/yasakani && cd yasakani, then follow "
                "BUILDING.md: Linux CUDA (sm_70/86/89/120/120a), experimental HIP (gfx1100/1200/1151), "
                "or Vulkan; the browser quickstart (`./START.sh`) downloads a yasakani-format model",
                "serve: python -m yasakani serve binds the OpenAI+Anthropic API on 127.0.0.1:8765 "
                "(one request at a time; `--device N` picks the GPU, `--max-ctx` sizes the RotG4 KV)",
            ),
            verify_port=8765,
        ),
        ("qwen4exp", "qwen4", "qwen38", "inkling", "gemma"),
        note="single-GPU C++/CUDA engine for Qwen3.8-27B / Qwen4-35B-A3B (Inkling-2 Mini, Gemma 4 31B "
             "experimental): 4-bit RotG4 KV + opt-in CUDA VMM dynamic KV (YSKN_Q4_DYNAMIC_KV), in-engine "
             "Q8 DFlash2 tree-8 / specx wide-copy speculation, OpenAI+Anthropic API on :8765 with live "
             "draft_accept_rate telemetry in /health. NeuralSplice delegates speculation to it "
             "(double-speculation guard); a native LSP1 worker is still the missing wire",
    ),
}

# ---------------------------------------------------------------- matrix ----
# Ranked fastest-first per (hardware class, model family). "*" is the
# fallback row. Every gain number cites its evidence; guesses are banned —
# a row without a defensible number carries gain=None and never prints
# the startup hint.

_MATRIX: dict[str, dict[str, tuple[RankedEngine, ...]]] = {
    "apple-silicon": {
        "inkling": (
            RankedEngine(
                "mlx-serve",
                "Tier-1 native Metal; native Inkling-2-Mini DFlash2 is capability-probed — "
                "delegation fires only when the server advertises it",
                "upstream",
            ),
            RankedEngine(
                "tensorfold", "v1.4.7+ native MTP/DFlash2 with zero-conflict delegation", "upstream",
            ),
            RankedEngine("llamacpp", "portable baseline", "tier1"),
        ),
        "hy_v4_flash": (
            RankedEngine(
                "sushi", "STQ/EXL3 packs; its arch registry claims hy_v4_flash natively", "upstream",
            ),
            RankedEngine(
                "tensorfold", "v1.4.7+ native hy4_flash family + DFly2 speculation", "upstream",
            ),
            RankedEngine("llamacpp", "portable baseline", "tier1"),
        ),
        "deepseek_v41": (
            RankedEngine(
                "mlx-serve", "Tier-1 native Metal engine; runs the ddalcu lossless pack in stock mlx-serve",
                "upstream",
                # The pack is ~477 GB of weights (288 GB resident + 189 GB
                # Engram); the receipt host is a 512 GB unified-memory Mac.
                min_mem_gb=500,
            ),
            RankedEngine(
                "omlx", "continuous batching; oMLX path needs Engram SSD offload on for the 189 GB tables",
                "upstream",
                # Engram streams 189 GB from SSD but the resident trunk is ~288 GB.
                min_mem_gb=320,
            ),
            RankedEngine("llamacpp", "portable baseline", "tier1"),
        ),
        "*": (
            RankedEngine(
                "omlx",
                "continuous batching + SSD prefix cache; the measured multi-request winner on Metal",
                "upstream",
            ),
            RankedEngine(
                "tqllm",
                "upstream reports ~1.45x long-prompt prefill on M5 Pro via FFN split to the ANE",
                "upstream", gain=1.45, gain_scope="long-prompt prefill (M5 Pro)",
            ),
            RankedEngine(
                "mlx-serve", "Tier-1 native Metal engine", "tier1",
            ),
            RankedEngine("llamacpp", "portable baseline", "tier1"),
        ),
        "moe": (
            RankedEngine(
                "omlx", "continuous batching over Metal; MoE memory-bandwidth efficient",
                "upstream",
            ),
            RankedEngine("llamacpp", "portable baseline", "tier1"),
        ),
    },
    "apple-silicon-linux": {
        "*": (
            RankedEngine(
                "omarchy-mlx", "Vulkan/Honeykrisp build; only Linux-Apple GPU path with parity receipts",
                "receipt",
            ),
            RankedEngine("llamacpp", "Vulkan path", "tier1"),
        ),
        "inkling": (
            RankedEngine(
                "omarchy-mlx",
                "mlx-lm inkling2-dflash2 patch drafts in-process; delegation is capability-probed, "
                "never assumed — a server that advertises nothing keeps `splice up`'s own drafter",
                "upstream",
            ),
            RankedEngine(
                "tensorfold", "v1.4.7+ native MTP/DFlash2 with zero-conflict delegation", "upstream",
            ),
            RankedEngine("llamacpp", "Vulkan path", "tier1"),
        ),
        "hy_v4_flash": (
            RankedEngine(
                "tensorfold", "v1.4.7+ native hy4_flash family + DFly2 speculation on Vulkan", "upstream",
            ),
            RankedEngine("llamacpp", "Vulkan path", "tier1"),
        ),
    },
    "nvidia-cuda": {
        "hy_v4_flash": (
            RankedEngine(
                "tensorfold", "v1.4.7+ native hy4_flash family + DFly2 speculation on CUDA", "upstream",
            ),
            RankedEngine("llamacpp", "portable baseline", "tier1"),
        ),
        "inkling": (
            RankedEngine(
                "tensorfold", "v1.4.7+ native MTP/DFlash2 on CUDA with zero-conflict delegation", "upstream",
            ),
            RankedEngine(
                "betelgeuse", "DFlash2 MXFP4 draft (sagittarius-a) for Qwen4-35B-A3B targets; SM86 binary", "upstream",
                isas=("sm_86",),  # the published binary is SM86-only
            ),
            RankedEngine(
                "llamacpp",
                "native --spec-type draft-dflash2 measured 1.304x/1.298x plain on DGX Spark GB10",
                "receipt", gain=1.304, gain_scope="GB10 DFlash2 managed decode vs plain (held-out, ABBA)",
            ),
        ),
        "glm_loop": (
            RankedEngine(
                "vllm",
                "MXFP8 weights as published (780 GB) with DFlash2 or MTP drafts; "
                "vLLM's recipe asks for 936 GB, e.g. one 4-GPU GB300 tray",
                "upstream", min_total_gb=872, isas=("sm_100+",), image="vllm/vllm-openai:glm54",
            ),
            RankedEngine(
                "sglang", "NVFP4 experts (RadixArk/GLM-5.4-NVFP4, 466 GB of weights before the KV cache)",
                "upstream", min_total_gb=435, isas=("sm_100+",), image="lmsysorg/sglang:glm-5.4",
            ),
        ),
        # Lead row for a discrete card with <=12 GiB dedicated VRAM — the
        # batched-serving engines' gains need concurrent KV headroom these
        # cards do not have; GGUF quants are the honest fit. Surfaced ahead
        # of the family rows in recommendations().
        "small-vram": (
            RankedEngine(
                "llamacpp",
                "GGUF Q4_K quants keep a 7-13B model inside 8-12 GB of VRAM; "
                "llama.cpp's CUDA path is the measured portable baseline "
                "where the serving engines cannot batch",
                "tier1",
            ),
            RankedEngine(
                "ollama",
                "llama.cpp cores behind a packaged installer — the lowest-"
                "friction serve path on a consumer card, Windows included",
                "upstream",
            ),
        ),
        "*": (
            # The published binary is SM86-only; _supports() keeps it to the
            # Qwen4/Inkling families it actually accelerates.
            RankedEngine(
                "betelgeuse",
                "Qwen4-35B-A3B specialist: VMM expert bank + BasinKV NVFP4 host KV + "
                "DFlash2 draft; upstream-validated on RTX 30-series SM86",
                "upstream", isas=("sm_86",),
            ),
            RankedEngine(
                "vllm", "paged continuous batching; ~2x serving throughput vs llama.cpp on CUDA (upstream benches)",
                "upstream", gain=2.0, gain_scope="batched CUDA serving throughput vs llama.cpp",
                # The ~2x number is batched serving: model + concurrent KV
                # must share the card, which needs more than a consumer
                # tier's VRAM.
                min_vram_gb=15,
            ),
            RankedEngine("sglang", "Tier-1 CUDA adapter", "tier1", min_vram_gb=15),
            RankedEngine(
                "tqllm", "TurboQuant C++ path for Qwen4/Inkling/Gemma/Nemotron-H",
                "upstream",
            ),
            RankedEngine(
                "bare", "GB10-only pure-Rust sm_121a runtime (DGX Spark, Ascent GX10)",
                "upstream", isas=("sm_121",),
            ),
            RankedEngine("llamacpp", "portable baseline", "tier1"),
        ),
    },
    "amd-vulkan": {
        "glm_loop": (
            RankedEngine(
                "vllm", "MXFP8 weights as published (780 GB); vLLM's recipe uses one 8-GPU MI350X node",
                "upstream", min_total_gb=872, isas=("gfx950",), image="vllm/vllm-openai-rocm:glm54",
            ),
        ),
        "*": (
            RankedEngine(
                "plasm",
                "bare-metal gfx1201 kernels over /dev/kfd; upstream reports 462 tok/s EXL3-INT8 on R9700",
                "upstream", isas=("gfx1201",),
            ),
            RankedEngine(
                "plasm",
                "Strix Halo gfx1151 kernels: QSA long-context, chunked prefill, WMMA GEMM over /dev/kfd",
                "upstream", isas=("gfx1151",),
            ),
            RankedEngine("llamacpp", "only verified engine on RDNA today (Vulkan backend)", "receipt"),
        ),
    },
    "intel-xe": {
        "*": (
            RankedEngine("llamacpp", "Vulkan candidate for Arc Xe; not measured here", "upstream"),
        ),
    },
    "cpu": {
        "*": (
            RankedEngine("llamacpp", "only CPU-verified path", "receipt"),
        ),
    },
}

# --------------------------------------------------------- classification ---

def runs_on_isa(isa: str, wanted: Sequence[str]) -> bool:
    """Whether an engine with kernels for the instruction sets in `wanted` runs on a GPU that reports `isa`.

    "sm_86" means that one only, "sm_100+" that CUDA compute capability or a later one. An empty `wanted` runs
    on any GPU, and it is all that matches a GPU whose driver reports no instruction set."""
    def matches(want: str) -> bool:
        if not want.endswith("+"):
            return isa == want
        return isa.startswith("sm_") and int(isa[3:]) >= int(want[3:-1])

    return not wanted or any(matches(want) for want in wanted)


# Model id substring -> family class used by the matrix + tqllm support table.
_MODEL_FAMILIES: tuple[tuple[re.Pattern, str], ...] = tuple(
    (re.compile(pat, re.IGNORECASE), cls)
    for pat, cls in (
        (r"deepseek[-_]?v?4\.1|deepseek[-_]?v?41", "deepseek_v41"),
        (r"hy[-_ ]?v?4(?:\.\d+)?[-_ ]?flash|hy_v4_flash|hy4_flash", "hy_v4_flash"),
        (r"muse[-_ ]?glimmer", "muse_glimmer"),
        (r"nemo[-_ ]?chonk", "nemochonk"),
        (r"mistral[-_ ]?5(?!\d)", "mistral5"),
        (r"nemotron[-_ ]?(?:labs[-_ ]?)?cascade[-_ ]?3(?!\d)", "nemotron_cascade3"),
        (r"nemotron[-_]?h", "nemotron-h"),
        (r"glm[-_ ]?5[._-]4(?!\d)|glm[-_]?loop", "glm_loop"),
        (r"inkling", "inkling"),
        (r"gemma", "gemma"),
        (r"qwen4[-_]?(exp|moe)|qwen[-_]?4.*a\d+b", "qwen4exp"),  # Qwen4-35B-A3B is the MoE
        (r"qwen[-_]?4", "qwen4"),
        (r"qwen[-_]?3\.8", "qwen38"),
        (r"qwen[-_]?3\.5|qwen35", "qwen35"),
        (r"qwen[-_]?3[-_.]?next", "qwen3-next"),
        (r"qwen[-_]?3.*(moe|a\d+b)", "moe"),
        (r"qwen[-_]?3", "qwen3"),
        (r"moe|mixtral|a\d+b[-_]", "moe"),
    )
)


def classify_model(model_id: str) -> str:
    for pat, cls in _MODEL_FAMILIES:
        if pat.search(model_id):
            return cls
    return "*"


def _label(vendor: str, name: str) -> str:
    """'NVIDIA GeForce RTX 3090', not 'NVIDIA NVIDIA GeForce RTX 3090': probes report the vendor inside the name."""
    return name if name.lower().startswith(vendor.lower()) else f"{vendor} {name}"


def _largest(accelerators: Sequence[Accelerator], vendor: str) -> Accelerator | None:
    """The vendor's GPU with the most memory of its own; the first in bus order when they are level."""
    gpus = [a for a in accelerators if a.vendor == vendor and a.kind == "gpu"]
    return max(gpus, key=lambda a: a.dedicated_memory_bytes or 0, default=None)


# GPU vendor, serving class and label, in the order in which one vendor speaks for a host that has several.
# A GPU that is known to be integrated yields to a card of any vendor: see _class_gpus.
_VENDOR_CLASSES = (("nvidia", "nvidia-cuda", "NVIDIA"), ("amd", "amd-vulkan", "AMD"), ("intel", "intel-xe", "Intel"))


def _class_gpus(inv: HostInventory) -> list[Accelerator]:
    """The GPUs that speak for the host: one vendor's, or all of them on a host without a vendor listed above.

    An engine for one vendor's GPUs cannot put a model on another's, and an integrated GPU beside a card is not
    what serves, so only these count toward what fits."""
    gpus = [a for a in inv.accelerators if a.kind == "gpu"]
    for pool in ([a for a in gpus if not a.unified_memory], gpus):
        for vendor, _, _ in _VENDOR_CLASSES:
            if found := [a for a in pool if a.vendor == vendor]:
                return found
    return gpus


def classify_host(inv: HostInventory) -> HwClass:
    """Collapse the probe's accelerator list into one serving class.

    Discrete accelerators outrank the SoC — an RTX host with integrated
    graphics is served by its NVIDIA class, not by 'cpu'. Of several GPUs
    of one vendor, the one with the most memory speaks for the host."""
    accels, serving = list(inv.accelerators), _class_gpus(inv)
    for vendor, cls, label in _VENDOR_CLASSES:
        if top := _largest(serving, vendor):
            name = _label(label, top.name)
            return HwClass(cls, f"{name} ({top.isa})" if top.isa else name, isa=top.isa)
    apples = [a for a in accels if a.vendor == "apple"]
    if apples or (inv.os == "darwin" and inv.machine == "arm64"):
        ane = any(a.kind == "npu" and "Neural Engine" in a.name for a in accels)
        cls = "apple-silicon" if inv.os == "darwin" else "apple-silicon-linux"
        return HwClass(cls, inv.cpu_model or "Apple Silicon",
                       "ANE present" if ane else "no ANE detected")
    return HwClass("cpu", inv.cpu_model or platform.machine() or "generic CPU")


# ------------------------------------------------------------- recommend ----

def _supports(info: EngineInfo, model_family: str) -> bool:
    return "*" in info.model_families or model_family in info.model_families


# A discrete card at or under this much dedicated VRAM cannot hold a
# model plus concurrent KV — the batched-serving rows' gains do not
# transfer, so the portable llama.cpp path leads instead.
SMALL_DISCRETE_VRAM_GB = 12

# Drivers reserve some memory: a nominal 16 GiB card can report 16311 MiB.
# Use the same lower bound as the CUDA serving rows, not a product-name test.
NATIVE_16_GIB_BACKENDS = {"nvidia-cuda": "CUDA", "amd-vulkan": "Vulkan", "intel-xe": "Vulkan"}


def _native_16_gib(ranked: tuple[RankedEngine, ...], backend: str, note: str) -> tuple[RankedEngine, ...]:
    """Prefer single-stream GGUF without promising a batched speedup on this card."""
    reason = f"16 GiB: run native llama-server ({backend})"
    if not note:
        reason += " with a 7-8B Q4_K_M GGUF"
    reason += "; keep all layers on GPU and leave room for the KV cache"
    if backend == "CUDA":
        reason += "; with a SandRunes worker installed, try splice up MODEL.gguf --gguf-backend sandrune"
    if note:
        reason += f" [{note}]"
    lead = RankedEngine("llamacpp", reason, "tier1" if backend == "CUDA" else "upstream")
    alternatives = []
    for row in ranked:
        if row.family == lead.family:
            continue
        if row.family == "vllm":
            # Still eligible on Linux, but don't let hint_line advertise
            # the generic ~2x concurrent-serving result for local decode.
            row = replace(row, reason="CUDA batching if weights and concurrent KV fit", gain=None, gain_scope="")
        alternatives.append(row)
    return (lead, *alternatives)


def _discrete_vram_gb(host: HostInventory, isas: Sequence[str] = ()) -> float | None:
    """Largest dedicated VRAM across the non-unified serving GPUs that can run `isas`, in GiB.

    A card whose kernels an engine cannot run does not add headroom for it.
    Unified-memory accelerators (Apple Silicon, GB10's LPDDR pool) report
    through host RAM, not this field; an accelerator that reports no
    dedicated bytes is skipped — unknown VRAM never gates."""
    best: float | None = None
    for accel in _class_gpus(host):
        if accel.unified_memory or not runs_on_isa(accel.isa, isas):
            continue
        if accel.dedicated_memory_bytes is None or accel.dedicated_memory_bytes <= 0:
            continue
        gb = accel.dedicated_memory_bytes / (1 << 30)
        if best is None or gb > best:
            best = gb
    return best


# Families only their own rows can serve: the generic and weight-format rows
# would name engines that cannot load them, or cards that cannot hold them.
OWN_ROWS_ONLY = frozenset({"glm_loop"})


def _own_rows_family(model_path: str | Path | None) -> str:
    """The OWN_ROWS_ONLY family a model on disk belongs to, from its config.json or its name; "" for others."""
    if not model_path:
        return ""
    path = Path(model_path)
    try:
        config = json.loads((path / "config.json").read_text()) if path.is_dir() else {}
    except (OSError, ValueError):
        config = {}
    kind = config.get("model_type") if isinstance(config, dict) else None
    for name in (kind, path.name):
        if isinstance(name, str) and (family := classify_model(name)) in OWN_ROWS_ONLY:
            return family
    return ""


def _total_gpu_gb(host: HostInventory, isas: Sequence[str] = ()) -> float | None:
    """GiB of memory over the serving GPUs that can run `isas`; None when one does not report its size.

    A card that cannot run an engine's kernels does not hold a share of the model for it."""
    gpus = [a for a in _class_gpus(host) if runs_on_isa(a.isa, isas)]
    if any(a.unified_memory for a in gpus):
        return host.ram_bytes / (1 << 30) if host.ram_bytes else None
    if any(not a.dedicated_memory_bytes for a in gpus):
        return None
    return sum(a.dedicated_memory_bytes for a in gpus) / (1 << 30)


def no_fit_note(host: HostInventory, model_family: str, model_path: str | Path | None = None) -> str:
    """Why a model that only fits large servers gets no recommendation here; "" when it gets one."""
    model_family = _own_rows_family(model_path) or model_family
    if model_family not in OWN_ROWS_ONLY or recommendations(host, (), model_family):
        return ""
    own = [r for rows in _MATRIX.values() for r in rows.get(model_family, ())]
    smallest = min(r.min_total_gb or 0 for r in own)
    wanted = ", ".join(dict.fromkeys(isa.replace("+", " or later") for r in own for isa in r.isas))
    total = _total_gpu_gb(host, tuple(dict.fromkeys(isa for r in own for isa in r.isas)))
    have = f"{total:.0f} GiB" if total is not None else "an unknown amount"
    reported = classify_host(host).isa or "no instruction set"
    return (f"no engine can serve {model_family} here: its published weights need Linux and GPUs of one of these "
            f"instruction sets ({wanted}) with at least {smallest} GiB in total; this host has {have} and its GPU "
            f"driver reports {reported}")


def recommendations(
    host: HostInventory,
    present_families: Sequence[str],
    model_family: str = "*",
    model_path: str | Path | None = None,
) -> list[Recommendation]:
    """Ranked install candidates: engines absent from `present_families`
    that can load the target model and rank above the best one installed.

    When `model_path` resolves to a recognizable weight format, engines
    that natively run that format lead the list — the generic matrix only
    fills in behind them, so a PTQ1_0 ternary pack surfaces the PrismML
    fork, a Strata checkpoint surfaces Strata, an MLX pack surfaces the
    Metal plugins, GGUF surfaces llama.cpp and safetensors vLLM/SGLang.
    """
    model_family = _own_rows_family(model_path) or model_family
    hw = classify_host(host)
    vram_gb = _discrete_vram_gb(host)
    serving_isas = [a.isa for a in _class_gpus(host)]

    def _eligible(row: tuple[RankedEngine, ...]) -> tuple[RankedEngine, ...]:
        """The rows a GPU in the serving pool can run, the first per engine family."""
        seen, out = set(), []
        for r in row:
            if r.family not in seen and (not r.isas or any(runs_on_isa(i, r.isas) for i in serving_isas)):
                seen.add(r.family)
                out.append(r)
        return tuple(out)

    rows = {key: _eligible(row) for key, row in _MATRIX.get(hw.cls, _MATRIX["cpu"]).items()}
    present = {f.lower() for f in present_families}
    ranked = rows.get(model_family) or rows.get("*", ())
    if ranked and ranked[0].isas and ranked[0].family in present:
        # An installed specialist serves only its own models, so it does not end the list as a general engine does.
        ranked = ranked[1:]
    if hw.cls == "nvidia-cuda" and vram_gb is not None and vram_gb <= SMALL_DISCRETE_VRAM_GB:
        # An 8-12 GB card cannot run the serving engines' batched
        # workload; the portable llama.cpp path (and its packaged sibling)
        # leads whatever family row survived, which fills in behind it.
        lead = rows.get("small-vram", ())
        seen = {r.family for r in lead}
        ranked = tuple(lead) + tuple(r for r in ranked if r.family not in seen)
    # The weight format names its native engines first — the match is the
    # file on disk, not the model id. A format the generic engines cannot
    # decode drops them entirely.
    fmt = detect_weight_format(model_path)
    # A format fit only counts where its engine runs — the matrix is
    # per-hw-class for the same reason; without this gate an HF
    # safetensors dir on Apple Silicon would surface vLLM/SGLang (CUDA
    # only) and an MLX pack on a CUDA host would surface oMLX (Metal only).
    fits = tuple(f for f in _FORMAT_RANK.get(fmt.fmt, ())
                 if f.hw is None or hw.cls in f.hw)
    fmt_ranked = [
        RankedEngine(f.family, f"{f.reason} [{fmt.note}]", f.evidence)
        for f in fits
    ]
    fmt_families = {f.family for f in fits}
    if fmt.fmt != "unknown" and fits:
        # Non-native engines cannot load the file; keep only the natives.
        merged = fmt_ranked + [r for r in ranked if r.family in fmt_families
                               and r.family not in {f.family for f in fmt_ranked}]
        ranked = tuple(merged)
    else:
        # unknown format — or a recognized one no engine on this hardware
        # class can serve: the per-class matrix is the honest fallback.
        ranked = tuple(fmt_ranked) + tuple(ranked)
    if model_family in OWN_ROWS_ONLY:
        ranked = rows.get(model_family, ())
    elif (vram_gb is not None and 15 <= vram_gb <= 16
          and hw.cls in NATIVE_16_GIB_BACKENDS and fmt.fmt in {"unknown", "gguf"}):
        ranked = _native_16_gib(ranked, NATIVE_16_GIB_BACKENDS[hw.cls], fmt.note if fmt.fmt == "gguf" else "")

    best_present = next((i for i, r in enumerate(ranked) if r.family in present), len(ranked))
    ram_gb = host.ram_bytes / (1 << 30) if host.ram_bytes else None
    out: list[Recommendation] = []
    for i, r in enumerate(ranked):
        if r.family in present or i >= max(best_present, 1):
            # already installed, or ranked no better than what is running
            continue
        if r.min_mem_gb is not None and ram_gb is not None and ram_gb < r.min_mem_gb:
            # The row assumes a workload whose resident weights alone do
            # not fit this host's memory tier (a 16 GB Mac cannot serve a
            # ~477 GB pack). Unknown RAM never gates — the probe is the
            # honest signal, not a guess.
            continue
        if r.min_vram_gb is not None:
            # Headroom counts on the cards that can run this row's kernels —
            # an incompatible card's VRAM is not available to it.
            row_vram = _discrete_vram_gb(host, r.isas)
            if row_vram is not None and row_vram < r.min_vram_gb:
                # The row assumes batched-serving headroom no eligible card
                # has — same honesty rule as min_mem_gb.
                continue
        if r.min_total_gb is not None:
            row_total = _total_gpu_gb(host, r.isas)
            if row_total is not None and row_total < r.min_total_gb:
                continue
        info = ENGINE_CATALOG.get(r.family)
        if info is None or not _supports(info, model_family):
            continue
        if info.runs_on is not None and host.os not in info.runs_on:
            # The engine cannot serve on this OS at all (vLLM/SGLang are
            # Linux-only; WSL2 is a different host). Do not recommend what
            # cannot run — a manual-steps footnote is not support.
            continue
        spec = resolve_install_spec(info.install, host.os) if info.install is not None else None
        out.append(
            Recommendation(
                engine=r.family,
                title=info.title,
                model_family=model_family,
                reason=r.reason,
                evidence=r.evidence,
                gain=r.gain,
                gain_scope=r.gain_scope,
                # "installable" means the automated path can run HERE —
                # a brew spec on Windows (without a windows platform_spec) or a
                # pipx spec for a Linux-only engine is a manual path on this host.
                # An image row is manual too: the package it would install cannot load the model.
                installable=(spec is not None and spec.kind != "manual" and not r.image
                             and (spec.platforms is None or host.os in spec.platforms)),
                install_command=f"docker pull {r.image}" if r.image else f"splice engines install {r.family}",
            )
        )
    return out


def hint_line(recs: Sequence[Recommendation]) -> str | None:
    """The single startup/doctor line — only for a quantified, material
    gain. Use one sentence, the number, the exact next command."""
    for rec in recs:
        if rec.gain is not None and rec.gain >= MATERIAL_GAIN:
            scope = f" on {rec.gain_scope}" if rec.gain_scope else ""
            return (
                f"splice: {rec.title} — {rec.evidence}-reported ~{rec.gain:g}x "
                f"faster{scope} — {rec.install_command}"
            )
    return None


# ---------------------------------------------------------------- install ---

def health_probe(port: int, *, timeout_s: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=timeout_s) as resp:
            return resp.status == 200
    except (OSError, http.client.HTTPException, ValueError):
        return False


def wait_healthy(port: int, wait_s: float, *, probe: Callable[[int], bool] = health_probe,
                 sleep: Callable[[float], None] = time.sleep) -> bool:
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if probe(port):
            return True
        sleep(1.0)
    return probe(port)


# How to get each installer tool when the probe finds it missing. The
# hint names the tool AND the next action — "install the tool first" is
# not a plan.
_TOOL_INSTALL_HINTS: dict[str, str] = {
    "brew": "install Homebrew first: https://brew.sh — "
            "or use the engine's manual path",
    "pipx": "install pipx first: `python3 -m pip install --user pipx` "
            "(or `brew install pipx`)",
    "pip": "install Python's pip first: https://pip.pypa.io",
    "curl": "install curl via your OS package manager",
    "winget": "install App Installer (winget) from the Microsoft Store, or download "
              "the official Windows release zip from https://github.com/ggml-org/llama.cpp/releases",
}


# Spawnable native LSP1 worker binaries that back managed decode per family.
# An HTTP server (e.g. llama-server.exe :8080) is proxy-only without its
# corresponding LSP1 worker binary.
MANAGED_WORKER_BINS: dict[str, str] = {
    "llamacpp": "ls-worker-llamacpp",
    "sandrune": "ls-worker-sandrune",
    "strata": "ls-worker-strata-q4",
    "prism": "ls-worker-prismml",
}


def find_managed_worker(
    family: str,
    *,
    system: str | None = None,
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] | None = None,
    native_dir: Path | None = None,
) -> str | None:
    """Locate the local spawnable LSP1 worker binary for `family`, or None."""
    base = MANAGED_WORKER_BINS.get(family)
    if not base:
        return None
    os_name = (system or platform.system()).lower()
    is_win = os_name == "windows"
    env_map = os.environ if env is None else env
    probe = which or shutil.which

    eu = family.upper().replace("-", "_")
    override = env_map.get(f"LS_{eu}_BIN")
    if override:
        if os.path.isfile(override):
            return override
        if is_win and not override.lower().endswith(".exe") and os.path.isfile(override + ".exe"):
            return override + ".exe"
        found = probe(override)
        if found:
            return found

    candidates = (base + ".exe", base) if is_win else (base,)
    ndir = native_dir
    if ndir is None:
        ndir = Path(__file__).resolve().parents[3] / "layer-splice" / "native"
    for cand in candidates:
        p = ndir / cand
        if p.is_file():
            return str(p)
    for cand in candidates:
        found = probe(cand)
        if found:
            return found
    return None


def engine_mode_summary(
    present_http: Sequence[str],
    *,
    system: str | None = None,
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] | None = None,
    native_dir: Path | None = None,
) -> dict[str, Any]:
    """Distinguish live HTTP-only endpoints from spawnable managed LSP1 workers."""
    os_name = (system or platform.system()).lower()
    http_endpoints = sorted({f.lower() for f in present_http if f})
    managed_workers: dict[str, str] = {}
    for family in sorted(MANAGED_WORKER_BINS):
        found = find_managed_worker(
            family, system=os_name, env=env, which=which, native_dir=native_dir,
        )
        if found:
            managed_workers[family] = found
    http_only = [f for f in http_endpoints if f in MANAGED_WORKER_BINS and f not in managed_workers]
    mode_note: str | None = None
    if http_only:
        worker_name = "ls-worker-llamacpp.exe" if os_name == "windows" else "ls-worker-llamacpp"
        build_hint = (
            "packaging/windows/build-worker-llamacpp.ps1"
            if os_name == "windows"
            else "make -C layer-splice/native ls-worker-llamacpp"
        )
        mode_note = (
            f"HTTP-only endpoint(s) active ({', '.join(http_only)}) without a spawnable "
            f"managed LSP1 worker ({worker_name}); bare `splice up` runs in http-proxy mode "
            f"(no speedup). Build {worker_name} ({build_hint}) or set LS_LLAMACPP_BIN for managed decode."
        )
    return {
        "http_endpoints": http_endpoints,
        "managed_workers": sorted(managed_workers),
        "managed_worker_paths": managed_workers,
        "http_only_endpoints": http_only,
        "mode_note": mode_note,
    }


def _tool_hint(tool: str) -> str:
    return _TOOL_INSTALL_HINTS.get(tool, f"install {tool} first")


def plan_install(family: str, *, system: str | None = None) -> dict[str, Any] | None:
    info = ENGINE_CATALOG.get(family)
    if info is None or info.install is None:
        return None
    spec = resolve_install_spec(info.install, system)
    return {
        "engine": family,
        "title": info.title,
        "kind": spec.kind,
        "commands": [list(c) for c in spec.commands],
        "manual_steps": list(spec.manual_steps),
        "launch": spec.launch,
        "verify_port": spec.verify_port,
        "notes": spec.notes,
        "platforms": list(spec.platforms) if spec.platforms else None,
    }


def run_install(
    family: str,
    *,
    auto: bool,
    dry_run: bool,
    run: Callable[[Sequence[str], float], None] | None = None,
    confirm: Callable[[str], bool] | None = None,
    err=None,
    system: str | None = None,
    which: Callable[[str], str | None] | None = None,
) -> tuple[dict[str, Any] | None, int]:
    """Execute an engine's InstallSpec. Never silent: a TTY answers one
    confirm prompt, a non-TTY caller needs --auto-install, --dry-run
    always just prints. Returns (plan, exit_code); plan is None when the
    engine has no install spec at all. Command failures return an exit
    code, never raise — a failed install must not crash `splice init`.

    Exit codes: 0 installed/dry-run, 1 declined, 2 usage (unknown engine,
    manual path, platform the spec does not cover, non-interactive
    without --auto-install), 3 installer tool missing, 4 timeout,
    5 command exited nonzero."""
    err = err or sys.stderr  # looked up per call so redirected stderr is honoured
    os_name = (system or platform.system()).lower()
    spec_plan = plan_install(family, system=os_name)
    if spec_plan is None:
        print(f"splice engines install: unknown engine or no install spec for {family!r}",
              file=err)
        return None, 2
    raw_spec = ENGINE_CATALOG[family].install
    assert raw_spec is not None
    spec = resolve_install_spec(raw_spec, os_name)
    if dry_run:
        spec_plan["dry_run"] = True
        return spec_plan, 0
    system = os_name
    if spec.kind == "manual" or not spec.commands:
        steps = spec.manual_steps or ("see upstream docs: " + ENGINE_CATALOG[family].upstream,)
        spec_plan["manual"] = True
        print(f"splice: {spec_plan['title']} has no automated installer — upstream steps:",
              file=err)
        for i, step in enumerate(steps, 1):
            print(f"  {i}. {step}", file=err)
        return spec_plan, 2
    if spec.platforms is not None and system not in spec.platforms:
        covered = "/".join(spec.platforms)
        spec_plan["platform_blocked"] = system
        print(f"splice: {spec_plan['title']}'s automated install ({spec.kind}) covers "
              f"{covered} only — this host is {system}. Upstream path:", file=err)
        for i, step in enumerate(spec.manual_steps or ("see: " + ENGINE_CATALOG[family].upstream,), 1):
            print(f"  {i}. {step}", file=err)
        return spec_plan, 2
    if not auto:
        question = (f"install {spec_plan['title']} via "
                    f"{' + '.join(c[0] for c in spec.commands)}?")
        if confirm is None:
            if not sys.stdin.isatty():
                print("splice engines install: refusing without --auto-install "
                      "(non-interactive)", file=err)
                return spec_plan, 2
            def confirm(q):
                return input(f"{q} [y/N] ").strip().lower() in ("y", "yes")
        if not confirm(question):
            print("splice engines install: declined", file=err)
            return spec_plan, 1
    probe = which or shutil.which
    missing = sorted({c[0] for c in spec.commands if probe(c[0]) is None})
    if missing:
        spec_plan["missing_tools"] = missing
        for tool in missing:
            print(f"splice engines install: {tool!r} not found — {_tool_hint(tool)}, "
                  f"then re-run `splice engines install {family}`", file=err)
        return spec_plan, 3
    runner = run or _default_runner
    argv: Sequence[str] = spec.commands[0]
    try:
        for argv in spec.commands:
            runner(argv, INSTALL_TIMEOUT_S)
    except FileNotFoundError as error:
        tool = str(error.filename or argv[0])
        spec_plan["missing_tools"] = [tool]
        print(f"splice engines install: {tool!r} not found — {_tool_hint(tool)}, "
              f"then re-run `splice engines install {family}`", file=err)
        return spec_plan, 3
    except subprocess.TimeoutExpired:
        print(f"splice engines install: {argv[0]!r} timed out "
              f"after {INSTALL_TIMEOUT_S:.0f}s — retry or check the network",
              file=err)
        return spec_plan, 4
    except (OSError, RuntimeError) as error:
        print(f"splice engines install: {error}", file=err)
        return spec_plan, 5
    return spec_plan, 0


def _default_runner(argv: Sequence[str], timeout_s: float) -> None:
    proc = subprocess.run(
        list(argv), capture_output=True, text=True, timeout=timeout_s, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{' '.join(argv)} exited {proc.returncode}: "
            f"{(proc.stderr or proc.stdout).strip()[:400]}"
        )
