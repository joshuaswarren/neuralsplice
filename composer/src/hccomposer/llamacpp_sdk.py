# SPDX-License-Identifier: Apache-2.0
"""`splice install llamacpp`: llama.cpp patch + worker-build automation.

The managed-decode llama.cpp path used to be manual steps from
docs/standing-service.md: a clean checkout at the pinned revision, one
`git apply` of layer-splice/native/llama-ls-partial.patch, a CMake build of
llama-common + llama-server, and a make of ls-worker-llamacpp + ls-tokenizer.
This module does them with the same detect/apply/build contract as
strata_sdk.install, streaming concise progress lines to stderr.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Sequence

from hccomposer import strata_sdk

# A clean llama.cpp checkout at this revision is what the managed path is
# verified against (AGENTS.md Blackwell verification, docs/standing-service.md).
LLAMACPP_PINNED = "fb8774a79f7138415cb6d48d5fc85c632bfcdc0f"

PATCH = "layer-splice/native/llama-ls-partial.patch"

# cmake --build targets inside $LLAMA_BUILD, then the native make targets.
CMAKE_TARGETS = ("llama-common", "llama-server")
MAKE_TARGETS = ("ls-worker-llamacpp", "ls-tokenizer")
BUILD_DIR = "build-ls"
BUILD_TIMEOUT_S = 3600.0

# `--cuda-arch off` builds the CPU backend only; any other value (or auto
# detection) configures GGML_CUDA with that architecture.
CUDA_OFF = {"off", "none", "cpu", "0"}


def _git(llama: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(llama), *args],
        capture_output=True, text=True, timeout=120,
    )


def cuda_enabled(cuda_arch_arg: str | None) -> tuple[bool, str]:
    """(build CUDA?, CMAKE_CUDA_ARCHITECTURES value). Auto = nvcc on PATH."""
    if cuda_arch_arg is not None and cuda_arch_arg.strip().lower() in CUDA_OFF:
        return False, ""
    if cuda_arch_arg:
        return True, cuda_arch_arg.strip().replace(".", "")
    if shutil.which("nvcc") is None:
        return False, ""
    return True, strata_sdk.cuda_arch()


def plan(
    llama: Path,
    root: Path,
    *,
    build: Path,
    cuda: bool,
    cuda_arch: str,
    jobs: int,
) -> dict[str, Any]:
    """The steps install() will take, with the patch's detected state."""
    patch = root / PATCH
    state = (
        strata_sdk.patch_state(llama, patch) if patch.is_file() else "missing"
    )
    cmake = [
        "cmake", "-S", str(llama), "-B", str(build),
        "-DCMAKE_BUILD_TYPE=Release",
        # Always explicit: a reused build dir keeps GGML_CUDA=ON in
        # CMakeCache.txt otherwise, silently building CUDA for --cuda-arch off.
        "-DGGML_CUDA=ON" if cuda else "-DGGML_CUDA=OFF",
    ]
    if cuda:
        # With no GPU to ask, llama.cpp picks its own list; -U drops the value a reused build dir has cached.
        cmake.append(f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}" if cuda_arch else "-UCMAKE_CUDA_ARCHITECTURES")
    return {
        "llama": str(llama),
        "build": str(build),
        "patch": PATCH,
        "patch_state": state,
        "already_applied": state == "applied",
        "commands": [
            cmake,
            ["cmake", "--build", str(build), "--target", *CMAKE_TARGETS, f"-j{jobs}"],
            ["make", "-B", "-C", str(root / "layer-splice/native"),
             *MAKE_TARGETS, f"LLAMA_SRC={llama}", f"LLAMA_BUILD={build}"],
        ],
        "cuda": cuda,
        "cuda_arch": cuda_arch if cuda else "",
    }


def install(
    llama: Path,
    *,
    root: Path | None = None,
    build: Path | None = None,
    cuda_arch_arg: str | None = None,
    jobs: int = 8,
    no_build: bool = False,
    dry_run: bool = False,
    run: Callable[[Sequence[str], Path | None, float], None] | None = None,
    err=sys.stderr,
) -> tuple[dict[str, Any] | None, int]:
    """Patch-detect, patch-apply, then rebuild the llama.cpp worker pair.

    Returns (plan, exit_code): 0 done, 2 usage/precondition, 3 a patch that
    neither applies nor is already applied, 4 a build step that failed."""
    root = root or strata_sdk.repo_root()
    if root is None:
        print("splice install llamacpp: no NeuralSplice checkout found — the patch lives in "
              "the repo (layer-splice/native); run from a checkout", file=err)
        return None, 2
    llama = llama.resolve()
    if not (llama / "include/llama.h").is_file():
        print(f"splice install llamacpp: {llama} is not a llama.cpp checkout "
              "(include/llama.h missing) — pass --llamacpp-src or set LLAMA_SRC", file=err)
        return None, 2
    if not (root / PATCH).is_file():
        print(f"splice install llamacpp: patch {PATCH} is missing from {root}", file=err)
        return None, 2
    head = _git(llama, "rev-parse", "HEAD").stdout.strip()
    notes: list[str] = []
    if head != LLAMACPP_PINNED:
        notes.append(
            f"checkout is at {head[:12] or 'unknown'}, not the verified "
            f"{LLAMACPP_PINNED[:12]} — the patch was made against the pinned revision")
    build = (build or llama / BUILD_DIR).resolve()
    cuda, arch = cuda_enabled(cuda_arch_arg)
    result = plan(llama, root, build=build, cuda=cuda, cuda_arch=arch, jobs=jobs)
    result["head"] = head
    result["notes"] = notes
    if dry_run:
        result["dry_run"] = True
        return result, 0

    state = result["patch_state"]
    if state == "conflict":
        print(f"splice install llamacpp: {PATCH} neither applies cleanly nor is "
              "already applied — is the checkout clean at the pinned revision?", file=err)
        result["applied"] = []
        return result, 3
    applied: list[str] = []
    if state == "clean":
        proc = _git(llama, "apply", str(root / PATCH))
        if proc.returncode != 0:
            print(f"splice install llamacpp: git apply {PATCH} failed: "
                  f"{(proc.stderr or proc.stdout).strip()[:400]}", file=err)
            result["applied"] = applied
            return result, 3
        applied.append(PATCH)
    result["applied"] = applied
    result["already_applied"] = not applied

    if not no_build:
        steps = result["commands"]
        runner = run or (lambda argv, cwd, t: strata_sdk._default_run(argv, cwd, t, err=err))
        try:
            total = len(steps)
            for idx, argv in enumerate(steps, start=1):
                if err is not None:
                    print(
                        f"splice install llamacpp: [{idx}/{total}] {' '.join(str(a) for a in argv)}",
                        file=err, flush=True,
                    )
                t0 = time.monotonic()
                runner(argv, None, BUILD_TIMEOUT_S)
                if err is not None:
                    print(
                        f"splice install llamacpp: [{idx}/{total}] done ({time.monotonic() - t0:.1f}s)",
                        file=err, flush=True,
                    )
        except FileNotFoundError as exc:
            print(f"splice install llamacpp: {exc.filename or argv[0]!r} not found — "
                  "cmake, make and a C++ toolchain must be on PATH", file=err)
            return result, 4
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            print(f"splice install llamacpp: build failed: {exc}", file=err)
            return result, 4
        server = build / "bin" / ("llama-server.exe" if os.name == "nt" else "llama-server")
        worker = root / "layer-splice/native" / (
            "ls-worker-llamacpp.exe" if os.name == "nt" else "ls-worker-llamacpp")
        notes.append(
            f"binaries: {server if server.is_file() else '(llama-server target)'} and "
            f"{worker if worker.is_file() else '(ls-worker-llamacpp)'}; point "
            "LS_LLAMA_SERVER_BIN / LS_LLAMACPP_BIN at them or add both dirs to PATH")
    return result, 0
