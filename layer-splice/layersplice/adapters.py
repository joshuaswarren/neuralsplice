"""Engine-adapter registry for the LayerSplice bench harness.

Every engine speaks the same frozen lsp1 worker contract:

    <worker> --model <path> --layers lo:hi --session <sid>
             --chan-in <name> --chan-out <name>
             [--first] [--last] [--hop --parts attn|mlp
              --chan-hop-in <n>|--chan-hop-out <n> --chan-out2 <n>]
             [--chan-kv <n> | --chan-kv-in <n>]
             [--ready-file <path>] [--report <path>]

An adapter entry declares how to spawn that engine's worker process so the
harness never grows per-engine branches:

  {"bin": <name>}                   — native worker binary
  {"py": interpreter, "worker": script} — python worker
  "extra": [...], "env": {...}, "flag_overrides": {canonical: actual}
  "verify": True                    — the worker answers FLAG_VERIFY with one
                                      argmax per row and rolls back on COMMIT,
                                      so the door may draft against it
  "gguf": True                      — the worker loads GGUF packs only
  "imports": module, "path_env": V  — spawnable only where its interpreter
                                      imports module, with $V on PYTHONPATH

Engines whose flag names differ map them through flag_overrides.

Discovery is env-first and machine-clean — nothing here points at a
developer's home directory:

  "bin" entries are bare binary names. At spawn time the repo's own build
  output (``native/<name>`` beside this package) is preferred, then PATH.
  ``LS_<ENGINE>_BIN`` overrides both.
  "py" entries default to the interpreter running layersplice
  (``sys.executable``); engines that need a different interpreter — a
  pinned mlx build, a foreign venv — set ``LS_<ENGINE>_PY``.
  ``LS_<ENGINE>_WORKER`` overrides the python worker script the same way.
"""

import json
import os
import re
import shutil
import sys
from pathlib import Path

from .checkout import LS_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE = str(LS_ROOT / "native")
MLX_WORKER = os.path.join(HERE, "worker_mlx.py")
OMLX_WORKER = os.path.join(HERE, "worker_omlx.py")
PHOSPHENE_WORKER = os.path.join(HERE, "worker_phosphene.py")
STRATA_CONTEXT = 262144


def _xdg_venv_python(*parts):
    """A python under $XDG_DATA_HOME (default ~/.local/share), when present."""
    data_home = os.environ.get(
        "XDG_DATA_HOME", os.path.expanduser(os.path.join("~", ".local", "share")))
    path = os.path.join(data_home, *parts)
    return path if os.path.isfile(path) else None


# New layouts must delegate the full forward to the model implementation.
# worker_mlx reconstructs individual layers with a shared attention mask;
# it cannot stand in for a per-layer SWA, GDP or Mamba-2 implementation.
# These are candidates only: the installed engine must still load the pack.
WHOLE_MODEL_WORKERS = {
    "gguf": {"llamacpp", "llamacpp-cpu", "prismml"},
    "hf": {"omlx"},
}


SPECS = {
    # --- mlx family: same lsp1 worker script, engine = interpreter env ---
    # Each of these needs the interpreter of ITS pinned mlx build; the
    # default is the interpreter running layersplice, so point
    # LS_<ENGINE>_PY at the engine's python (e.g. the bench venv that has
    # that mlx build installed).
    "omarchy-mlx": {
        "worker": MLX_WORKER,
        "verify": True,
    },
    "mlx-lm": {  # upstream mlx/mlx-lm release build
        "worker": MLX_WORKER,
        "verify": True,
    },
    "omlx": {
        # oMLX's own BatchedEngine (worker_omlx.py) on oMLX's pinned mlx;
        # the checkout comes from OMLX_SRC, as the worker's --omlx-src does.
        "worker": OMLX_WORKER,
        "imports": "omlx.engine.batched",
        "path_env": "OMLX_SRC",
        "verify": True,
    },
    "mlx-serve": {  # mlx_omarchy_serve packaged venv (distinct mlx build)
        "py": _xdg_venv_python("mlx-omarchy", "venv", "bin", "python"),
        "worker": MLX_WORKER,
        "verify": True,
    },
    # --- foreign engines: LSP1 worker binaries built by native/Makefile ---
    "llamacpp": {
        "bin": "ls-worker-llamacpp",
        "extra": ["--n-ctx", "8192", "--n-gpu-layers", "99"],
        "verify": True,
        "gguf": True,
    },
    "llamacpp-cpu": {  # same worker, all layers on NEON CPU
        "bin": "ls-worker-llamacpp",
        "verify": True,
        "gguf": True,
        "extra": ["--n-ctx", "8192", "--n-gpu-layers", "0", "--threads", "8"],
        # keep ggml from initializing CUDA at all: some ops would otherwise
        # split onto the adapter-hung eGPU and dominate the critical path
        "env": {"CUDA_VISIBLE_DEVICES": ""},
    },
    "strata-q4": {
        # Strata Q4Lite (.strata packs + RAM-locked PLE engrams + in-worker
        # DFlash2 Tree8 CUDA Graph speculation, default-ON exact mode on RTX 3090).
        "bin": "ls-worker-strata-q4",
        "extra": ["--n-ctx", str(STRATA_CONTEXT)],
        "verify": True,
        "strata": True,
        "probe_capabilities": True,
    },
    "phosphene": {
        "worker": PHOSPHENE_WORKER,
    },
    "sandrune": {
        # KyaniteLabs sandrune (llama.cpp fork): the same ls_worker_llamacpp
        # source linked against SandRunes — main (post-PR #395) ships all 9
        # llama_ls_* C API exports natively with zero patch required; older
        # trees (<= v0.10.3) require native/sandrune-ls-partial.patch:
        #   make ls-worker-llamacpp LLAMA_SRC=<sandrune> \
        #       LLAMA_BUILD=<sandrune>/build-ls
        # then rename/copy the output to ls-worker-sandrune.
        "bin": "ls-worker-sandrune",
        "extra": ["--n-ctx", "8192", "--n-gpu-layers", "99"],
        "gguf": True,
    },
    "prismml": {
        # PrismML-Eng/llama.cpp (branch `prism`, PTQ1_0/PQ2_0 ternary quants):
        # the same ls_worker_llamacpp source linked against a PrismML tree —
        #   make ls-worker-prismml LLAMA_SRC=<prismml> LLAMA_BUILD=<prismml>/build-ls
        # Only packs with an embedded NextN head can draft without a separate MTP model.
        "bin": "ls-worker-prismml",
        "extra": ["--n-ctx", "8192", "--n-gpu-layers", "99"],
        "verify": True,
        "gguf": True,
        # PrismML llama_ftype: PQ2_0, legacy PQ2_0, PTQ1_0. Only PTQ1_0 adds batched verification.
        "file_types": frozenset({141, 142, 143}),
    },
    "mlxserve-native": {
        # mlx-serve (Zig/Metal, ddalcu/mlx-serve): native
        # ls-worker-mlxserve built on a worktree carrying
        # native/mlx-serve-ls.patch —
        #   zig build ls-worker -Doptimize=ReleaseFast
        # (row 4; the worker drives the claimed family table's decoder
        # blocks over lsp1.h — qwen3 / qwen3_5 / qwen3_next block seams,
        # qwen4_exp monolith). Its hop token-ingest channel is --chan-tok.
        # No default bin path: the binary lives in the patched mlx-serve
        # checkout, so hosts point LS_MLXSERVE_NATIVE_BIN at it.
        "flag_overrides": {"--chan-hop-in": "--chan-tok"},
        # ls-worker-mlxserve resolves the pack through its family plugin
        # tables (src/ls_worker.zig): qwen3/qwen3_5/qwen3_next block seams,
        # qwen4_exp's hyper-connection trunk and the qwen3_5 prism arm whole
        # via table.forward (manifest layer_range:false, monolith:true).
        # A pack whose config model_type is not listed here must not spawn it;
        # the set mirrors the union of the four tables' claims.
        "model_types": {"qwen3", "qwen3_moe", "qwen3_moe_text",
                        "qwen3_5", "qwen3_5_text", "qwen3_5_moe",
                        "qwen3_5_moe_text", "minicpmv4_7", "qwen3_next",
                        "qwen4_exp", "qwen4_exp_text", "qwen4", "qwen4_text",
                        "qwen4_moe", "qwen4_moe_text"},
    },
    "sushi": {
        "manifest_only": True,
        # sushi (Zig/Metal, beamivalice/sushi — mlx-serve derivative):
        # native ls-worker-sushi built on a checkout carrying
        # native/sushi-ls.patch —
        #   zig build ls-worker -Doptimize=ReleaseFast
        # (row 18). No default bin path: the binary lives in the patched
        # sushi checkout, so hosts point LS_SUSHI_BIN at it. Upstream's
        # build graph is macOS-only (build.zig returns early on
        # non-macOS) — there is no Linux/Vulkan target. The worker gates
        # the pack on sushi's served arch-registry model_types
        # (src/arch/registry.zig); mimo_v2 is unsupported upstream since
        # 1.5.1 and step5_vl is unshipped, so neither is claimable.
        "model_types": {"qwen4_exp", "qwen4_moe", "deepseek_v41",
                        "glm5_next", "hy_v4_flash"},
    },
    "mtplx": {
        # MTPLX (youssofal/MTPLX, Apache-2.0) — macOS Apple Silicon
        # OpenAI+Anthropic-compat server on :8000. Discovery/catalog only:
        # it is an HTTP endpoint, not a spawnable LSP1 worker, so there is
        # no bin. Spec decode stays in-engine via the model's own MTP
        # heads (no external draft seam to hang an adapter on).
        "manifest_only": True,
    },
    "tensorfold": {
        # TensorFold v1.4.7+ (ashhart/TensorFold, Apache-2.0) — single-binary
        # Zig engine across Apple Metal, NVIDIA CUDA, AMD ROCm/HIP, and Vulkan
        # on :8080/:8400. Supports --myelin / --myelin-day0 kernel synthesis,
        # LBF11 lossless BF16 packing, prefix caching, native MTP/DFlash2,
        # spec_arbiter, and auto_serve_tuner. Composer discovery probes live
        # capabilities and delegates speculation/autotuning with zero conflict;
        # the separate native LSP1 worker (native/backends/ls_tensorfold.zig)
        # handles Qwen3.5 Metal layer cuts when built with TF_SRC.
        "manifest_only": True,
    },
    "yasakani": {
        # YASAKANI (yasakani-dev/yasakani, Apache-2.0 — source builds only;
        # the prebuilt Windows DLLs are never fetched): single-GPU C++/CUDA
        # engine for Qwen3.8-27B / Qwen4-35B-A3B (Inkling-2 Mini and Gemma 4
        # 31B experimentally), OpenAI+Anthropic API on 127.0.0.1:8765 with
        # 4-bit RotG4 KV and opt-in CUDA VMM page mapping
        # (YSKN_Q4_DYNAMIC_KV). Discovery/catalog only: an HTTP endpoint, not
        # a spawnable LSP1 worker, and speculation stays in-engine (Q8
        # DFlash2 tree-8 drafter / specx wide-copy — no external draft seam).
        "manifest_only": True,
    },
}


def _register(path):
    name = path.name.removesuffix(".engine.json")
    spec = json.loads(path.read_text())
    if (name in SPECS or name in {"smoke", "vllm", "sglang", "emmy"}
            or not re.fullmatch(r"[a-z][a-z0-9-]*", name)
            or not isinstance(spec, dict) or spec.keys() not in ({"bin"}, {"worker"})):
        raise ValueError(f"invalid or duplicate engine manifest: {path}")
    target = next(iter(spec.values()))
    if not isinstance(target, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", target):
        raise ValueError(f"expected worker basename: {path}")
    if "worker" in spec:
        script = path.with_name(target)
        if not script.is_file() or script.is_symlink() or script.suffix != ".py":
            raise ValueError(f"missing local worker: {script}")
        spec["worker"] = str(script)
    SPECS[name] = spec


for manifest in sorted((Path(HERE) / "engines").glob("*.engine.json")):
    _register(manifest)

# GGUF general.file_type values that only their dedicated fork worker decodes.
SPECIAL_GGUF_FILE_TYPES = frozenset(
    ft for spec in SPECS.values() for ft in spec.get("file_types", ()))


def _resolve_bin(name):
    """A bare worker name resolves repo-build first, then PATH via exec."""
    is_win = sys.platform == "win32" or os.name == "nt"
    if os.path.isabs(name):
        if os.path.isfile(name):
            return name
        if is_win and not name.lower().endswith(".exe") and os.path.isfile(name + ".exe"):
            return name + ".exe"
        return name
    candidates = [name + ".exe", name] if (is_win and not name.lower().endswith(".exe")) else [name]
    for cand in candidates:
        repo_bin = os.path.join(NATIVE, cand)
        if os.path.isfile(repo_bin):
            return repo_bin
    if is_win and not name.lower().endswith(".exe"):
        for cand in candidates:
            found = shutil.which(cand)
            if found:
                return found
    return name  # bare name: execvp searches PATH; spawn error names it


def foreign_cmd(engine, *, model, layers, session, chan_in, chan_out,
                first=False, last=False, hop=False, parts="all",
                chan_hop_in="", chan_hop_out="", chan_out2="",
                chan_kv="", chan_kv_in="", ready="", report="",
                extra_flags=None, inherit_env=True):
    """Build (argv, env); serialized plans must contain only engine overrides."""
    spec = SPECS[engine]
    fov = spec.get("flag_overrides", {})
    eu = engine.upper().replace("-", "_")

    def F(canon):
        return fov.get(canon, canon)

    py = os.environ.get(f"LS_{eu}_PY") or spec.get("py") or sys.executable
    worker = os.environ.get(f"LS_{eu}_WORKER") or spec.get("worker")
    binp = os.environ.get(f"LS_{eu}_BIN") or spec.get("bin")
    if worker is None and binp is None:
        raise SystemExit(f"{engine}: no worker/bin in SPECS — set LS_{eu}_BIN")
    if binp:
        binp = _resolve_bin(binp)
    argv = ([py, worker] if worker else [binp])
    argv += ["--model", model,
             "--layers", layers, "--session", session,
             F("--chan-in"), chan_in, F("--chan-out"), chan_out,
             "--parts", parts]
    if first:
        argv.append(F("--first"))
    if last:
        argv.append(F("--last"))
    if hop:
        argv.append(F("--hop"))
        if chan_hop_in:
            argv += [F("--chan-hop-in"), chan_hop_in]
        if chan_hop_out:
            argv += [F("--chan-hop-out"), chan_hop_out]
    if chan_out2:
        argv += [F("--chan-out2"), chan_out2]
    if chan_kv:
        argv += [F("--chan-kv"), chan_kv]
    if chan_kv_in:
        argv += [F("--chan-kv-in"), chan_kv_in]
    if ready:
        argv += ["--ready-file", ready]
    if report:
        argv += ["--report", report]
    argv += spec.get("extra", [])
    argv += extra_flags or []
    env = dict(os.environ) if inherit_env else {}
    env.update(spec.get("env", {}))
    return argv, env
