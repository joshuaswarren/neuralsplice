# SPDX-License-Identifier: Apache-2.0
"""`splice install strata`: Strata SDK patch + worker-build automation.

The managed-decode Strata path used to be three manual `git apply` steps and
four manual build commands from docs/standing-service.md. This module does
them: it detects whether each required patch in the series is already applied
(including overlapping multi-patch chains where later patches touch earlier
patch context), applies the ones that apply cleanly, refuses on a patch that
matches neither state (dirty tree or moved upstream), then runs the CMake
q4lite build, the ls-worker-strata-q4 make and the splice-core zig build while
streaming concise progress lines to stderr.
"""

from __future__ import annotations

from collections import deque
import os
import re
import selectors
import itertools
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Sequence

# A clean Strata checkout at this revision is what the managed path is
# verified against (docs/standing-service.md, the 3090 e2e receipt).
STRATA_PINNED = "5a08db6123e230a898198923ce5bdb55b9fc3b84"

# (repo-relative patch path, label) — applied in this order, as documented.
PATCHES = (
    ("receipts/2026-12-19-rtx3090-strata-e2e-managed/strata-rtx3090-e2e-defaults.diff",
     "e2e kernel-selection defaults"),
    ("layer-splice/native/strata-q4-prefix.patch", "q4 prefix interface"),
    ("layer-splice/native/strata-q4-prefill.patch", "q4 cold prefill"),
    ("layer-splice/native/strata-q4-parity.patch", "q4 greedy parity"),
    ("layer-splice/native/strata-q4-sm86-win-exact.patch", "q4 SM86 exact-window speed"),
    # A new patch, not an edit to the prefix patch above: checkouts that already
    # carry that one must still be recognized as patched.
    ("layer-splice/native/strata-q4-prefix-int8.patch", "q4 prefix int8 KV"),
    ("layer-splice/native/strata-q4-greedy-plain-step.patch", "q4 greedy parity after a plain round"),
    ("layer-splice/native/strata-q4-qualia-gdn.patch", "q4 opt-in SM80 Qualia GDN prefill"),
    ("layer-splice/native/strata-q4-batch-exact.patch", "q4 batched-slot greedy parity"),
)

# Revisions of series patches that shipped before. A checkout holding one was patched by this installer, so it can be
# reset and upgraded. Editing a patch in PATCHES means keeping its old revision here, or upgrades from it are refused.
RETIRED = {
    "layer-splice/native/strata-q4-prefix.patch": ("layer-splice/native/retired/strata-q4-prefix.r1.patch",),
    "layer-splice/native/strata-q4-sm86-win-exact.patch":
        ("layer-splice/native/retired/strata-q4-sm86-win-exact.r1.patch",),
}

CMAKE_TARGETS = ("q4lite_gpu", "q4lite_core", "strata_zstd_dec")
BUILD_TIMEOUT_S = 3600.0

_DIFF_GIT_RE = re.compile(r"^diff --git a/(.+) b/(.+)$")
_PROGRESS_PREFIXES = (
    "[",
    "-- ",
    "Building ",
    "Linking ",
    "Built target ",
    "Consolidate ",
    "Configuring ",
    "Generating ",
    "Scanning ",
    "make",
    "nvcc",
    "g++",
    "gcc",
    "clang",
    "zig",
    "error:",
    "fatal error:",
)


def repo_root(start: Path | None = None) -> Path | None:
    """The NeuralSplice checkout root (holds the patch files), or None when
    this is an installed package with no checkout beside it."""
    here = (start or Path(__file__)).resolve()
    for parent in (here, *here.parents):
        if (parent / "layer-splice/native").is_dir() and (parent / "composer").is_dir():
            return parent
    return None


def _git(strata: Path, *args: str, check: bool = False) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        ["git", "-C", str(strata), *args],
        capture_output=True, text=True, timeout=120,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"git -C {strata} {' '.join(args)} exited {proc.returncode}: "
            f"{(proc.stderr or proc.stdout).strip()[:400]}"
        )
    return proc


def patch_state(strata: Path, patch: Path) -> str:
    """'applied', 'clean' (applies), or 'conflict'. Detection only."""
    if _git(strata, "apply", "--check", str(patch)).returncode == 0:
        return "clean"
    if _git(strata, "apply", "--check", "-R", str(patch)).returncode == 0:
        return "applied"
    return "conflict"


def _patch_touched_files(patch: Path) -> set[str]:
    """Extract repo-relative paths touched by a unified diff."""
    paths: set[str] = set()
    try:
        text = patch.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return paths
    for line in text.splitlines():
        m = _DIFF_GIT_RE.match(line)
        if m:
            candidates = (m.group(1), m.group(2))
        elif line.startswith("--- a/"):
            candidates = (line[6:].split("\t", 1)[0],)
        elif line.startswith("+++ b/"):
            candidates = (line[6:].split("\t", 1)[0],)
        else:
            continue
        for raw in candidates:
            rel = raw.strip().strip('"')
            if not rel or rel == "/dev/null":
                continue
            p = Path(rel)
            if p.is_absolute() or ".." in p.parts:
                continue
            paths.add(rel)
    return paths


def _copy_subset(strata: Path, rel_paths: set[str], dest: Path) -> None:
    """Copy only the files touched by a patch series into a temp sandbox."""
    for rel in rel_paths:
        src = strata / rel
        if not src.is_file():
            continue
        dst = dest / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _init_sandbox(strata: Path, rel_paths: set[str], dest: Path) -> None:
    _copy_subset(strata, rel_paths, dest)
    subprocess.run(
        ["git", "-C", str(dest), "init", "-q"],
        capture_output=True, text=True, timeout=30, check=True,
    )


def series_states(strata: Path, patch_paths: Sequence[Path]) -> list[str]:
    """Series-aware patch-state detection for an ordered patch chain.

    Checks each patch individually first; when any patch reports 'conflict'
    (which happens in overlapping chains once later patches modify earlier
    patch context), simulates peeling applied patches in reverse order N..1
    and applying remaining patches in forward order 1..N inside an isolated
    temp copy of the touched files so `strata` itself is never mutated.
    """
    raw = [
        patch_state(strata, p) if p.is_file() else "missing"
        for p in patch_paths
    ]
    if "conflict" not in raw:
        return raw

    touched = _patch_series_files(patch_paths)
    if not touched:
        return raw

    n = len(patch_paths)
    peeled = [False] * n
    with tempfile.TemporaryDirectory(prefix="splice-strata-check-") as td:
        rev_dir = Path(td) / "rev"
        rev_dir.mkdir()
        _init_sandbox(strata, touched, rev_dir)
        for i in range(n - 1, -1, -1):
            p = patch_paths[i]
            if not p.is_file():
                continue
            if _git(rev_dir, "apply", "--check", "-R", str(p)).returncode == 0:
                if _git(rev_dir, "apply", "-R", str(p)).returncode == 0:
                    peeled[i] = True

        states = ["applied" if peeled[i] else raw[i] for i in range(n)]
        if any(not peeled[i] and patch_paths[i].is_file() for i in range(n)):
            fwd_dir = Path(td) / "fwd"
            fwd_dir.mkdir()
            _init_sandbox(strata, touched, fwd_dir)
            for i in range(n):
                if peeled[i] or not patch_paths[i].is_file():
                    continue
                p = patch_paths[i]
                if _git(fwd_dir, "apply", "--check", str(p)).returncode == 0:
                    if _git(fwd_dir, "apply", str(p)).returncode == 0:
                        states[i] = "clean"
                    else:
                        states[i] = "conflict"
                else:
                    states[i] = "conflict"
        return states


def _patch_series_files(patch_paths: Sequence[Path]) -> set[str]:
    touched: set[str] = set()
    for p in patch_paths:
        if p.is_file():
            touched.update(_patch_touched_files(p))
    return touched


def _content(path: Path) -> bytes | None:
    """A file's bytes with LF line ends, None when absent. No install writes a link or a directory."""
    if path.is_symlink() or path.is_dir():
        return b"\0not a regular file"
    return path.read_bytes().replace(b"\r\n", b"\n") if path.exists() else None


def _foreign_paths(strata: Path, root: Path) -> list[str]:
    """The patch-touched paths holding content that no install of this series wrote: anything staged, and any file that
    matches neither HEAD nor a state reached by applying some shipped revision of the series to HEAD. The pinned commit
    says nothing about who owns uncommitted changes, so a reset is safe only when this is empty."""
    choices = [(rel, *RETIRED.get(rel, ())) for rel, _ in PATCHES]
    touched = sorted(_patch_series_files([root / rel for options in choices for rel in options]))
    blobs = {}
    for rel in touched:
        shown = subprocess.run(["git", "-C", str(strata), "show", f"HEAD:{rel}"], capture_output=True, timeout=60)
        blobs[rel] = shown.stdout if shown.returncode == 0 else None
    known: dict[str, set[bytes | None]] = {rel: set() for rel in touched}
    for series in itertools.product(*choices):
        with tempfile.TemporaryDirectory(prefix="splice-strata-known-") as td:
            box = Path(td)
            for rel, blob in blobs.items():
                if blob is not None:
                    (box / rel).parent.mkdir(parents=True, exist_ok=True)
                    (box / rel).write_bytes(blob)
            subprocess.run(["git", "-C", td, "init", "-q"], capture_output=True, timeout=30, check=True)
            for patch in (None, *series):
                if patch is not None and _git(box, "apply", str(root / patch)).returncode != 0:
                    break
                for rel in touched:
                    known[rel].add(_content(box / rel))
    staged = _git(strata, "diff", "--cached", "--name-only", "HEAD", "--", *touched).stdout.split()
    return sorted(set(staged) | {rel for rel in touched if _content(strata / rel) not in known[rel]})


def _reset_patch_files(strata: Path, patch_paths: Sequence[Path]) -> list[str]:
    """Restore every file the patch series touches to HEAD and drop files it
    created, so a checkout carrying a stale revision of the series can be
    re-applied cleanly. Returns the paths reset (empty when nothing was)."""
    touched = _patch_series_files(patch_paths)
    if not touched:
        return []
    modified = set(_git(strata, "diff", "--name-only", "HEAD").stdout.split())
    untracked = set(_git(strata, "ls-files", "--others", "--exclude-standard").stdout.split())
    tracked = sorted(modified & touched)
    created = sorted(untracked & touched)
    if tracked:
        proc = _git(strata, "restore", "--source=HEAD", "--staged", "--worktree", "--", *tracked)
        if proc.returncode != 0:
            return []
    for rel in created:
        path = strata / rel
        if path.is_file() or path.is_symlink():
            path.unlink()
    return tracked + created


def cuda_arch() -> str:
    """The CUDA architectures of the installed GPUs as CMake's list: '86', or '86;120' for two unlike cards.

    Empty when nvidia-smi reports none: a guess would build a worker for somebody else's card."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return ""
    try:
        out = subprocess.run(
            [smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        ).stdout
    except (OSError, ValueError, subprocess.SubprocessError):
        return ""
    found = {line.strip().replace(".", "") for line in out.splitlines()}
    return ";".join(sorted((arch for arch in found if arch.isdigit()), key=int))


def _is_progress_line(line: str) -> bool:
    stripped = line.lstrip()
    return any(stripped.startswith(prefix) for prefix in _PROGRESS_PREFIXES)


def _default_run(
    argv: Sequence[str],
    cwd: Path | None,
    timeout_s: float,
    *,
    err=sys.stderr,
) -> None:
    proc = subprocess.Popen(
        list(argv),
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    tail: deque[str] = deque(maxlen=40)
    deadline = time.monotonic() + timeout_s
    seen = 0
    last_emit = time.monotonic()
    sel = selectors.DefaultSelector()
    sel.register(proc.stdout, selectors.EVENT_READ)
    try:
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                proc.kill()
                proc.wait()
                raise subprocess.TimeoutExpired(list(argv), timeout_s)
            events = sel.select(timeout=min(1.0, rem))
            if not events:
                if proc.poll() is not None:
                    break
                continue
            line = proc.stdout.readline()
            if line == "":
                break
            text = line.rstrip("\r\n")
            if not text:
                continue
            tail.append(text)
            seen += 1
            now = time.monotonic()
            if err is not None and (_is_progress_line(text) or seen == 1 or seen % 20 == 0 or now - last_emit >= 10.0):
                print(f"  {text[:200]}", file=err, flush=True)
                last_emit = now
        rem = max(0.0, deadline - time.monotonic())
        rc = proc.wait(timeout=rem)
    finally:
        sel.close()
        proc.stdout.close()
    if rc != 0:
        summary = "\n".join(tail).strip()[-400:]
        raise RuntimeError(
            f"{' '.join(str(a) for a in argv)} exited {rc}: {summary}"
        )


def plan(strata: Path, root: Path, *, cuda: str, jobs: int) -> dict[str, Any]:
    """The steps install() will take, with each patch's detected state."""
    patch_paths = [root / rel for rel, _ in PATCHES]
    states = series_states(strata, patch_paths)
    patches = [
        {"patch": rel, "label": label, "state": state}
        for (rel, label), state in zip(PATCHES, states, strict=True)
    ]
    build = strata / "build"
    return {
        "strata": str(strata),
        "patches": patches,
        "already_applied": bool(patches) and all(p["state"] == "applied" for p in patches),
        "commands": [
            ["cmake", "-S", str(strata / "engine/src/q4lite"), "-B", str(build),
             "-DCMAKE_BUILD_TYPE=Release", "-DQ4LITE_BW_Q4=ON",
             f"-DQ4LITE_CUDA_ARCH={cuda}"],
            ["cmake", "--build", str(build), "--target", *CMAKE_TARGETS,
             f"-j{jobs}"],
            ["make", "-B", "-C", str(root / "layer-splice/native"),
             "ls-worker-strata-q4", f"STRATA_SRC={strata}/engine",
             f"STRATA_Q4_BUILD={build}"],
        ],
        "zig": shutil.which("zig") is not None,
        "cuda_arch": cuda,
    }


def install(
    strata: Path,
    *,
    root: Path | None = None,
    cuda_arch_arg: str | None = None,
    jobs: int = 8,
    no_build: bool = False,
    dry_run: bool = False,
    run: Callable[[Sequence[str], Path | None, float], None] | None = None,
    err=sys.stderr,
) -> tuple[dict[str, Any] | None, int]:
    """Patch-detect, patch-apply, then rebuild the Strata worker.

    Returns (plan, exit_code): 0 done, 2 usage/precondition, 3 a patch that
    neither applies nor is already applied, 4 a build step that failed."""
    root = root or repo_root()
    if root is None:
        print("splice install strata: no NeuralSplice checkout found — the patches live in "
              "the repo (receipts/, layer-splice/native); run from a checkout", file=err)
        return None, 2
    strata = strata.resolve()
    if not (strata / "engine/src/q4lite").is_dir():
        print(f"splice install strata: {strata} is not a Strata checkout "
              "(engine/src/q4lite missing) — set --strata-src or $STRATA", file=err)
        return None, 2
    head = _git(strata, "rev-parse", "HEAD").stdout.strip()
    notes: list[str] = []
    if head != STRATA_PINNED:
        notes.append(
            f"checkout is at {head[:12]}, not the verified {STRATA_PINNED[:12]} — "
            "the patches were made against the pinned revision")
    for rel, _ in PATCHES:
        if not (root / rel).is_file():
            print(f"splice install strata: patch {rel} is missing from {root}", file=err)
            return None, 2
    cuda = cuda_arch_arg or cuda_arch()
    if not cuda:
        unknown = "nvidia-smi reports no GPU to build for — pass --cuda-arch, e.g. 86 or '86;120'"
        if not (dry_run or no_build):
            print(f"splice install strata: {unknown}", file=err)
            return None, 2
        notes.append(unknown)
    result = plan(strata, root, cuda=cuda, jobs=jobs)
    result["head"] = head
    result["notes"] = notes
    if dry_run:
        result["dry_run"] = True
        return result, 0

    patch_paths = [root / rel for rel, _ in PATCHES]
    if head == STRATA_PINNED and any(p["state"] == "conflict" for p in result["patches"]):
        # A checkout at the pinned revision carrying a stale revision of our
        # own patch series (e.g. strata-q4-sm86-win-exact.patch edited after
        # an older install) can be rebuilt from scratch: every dirty path our
        # patches touch goes back to HEAD, then the current series re-applies.
        # Only when every one of those paths is ours; anything else is the user's.
        foreign = _foreign_paths(strata, root)
        if foreign:
            print("splice install strata: not resetting the checkout; these files hold changes this installer did "
                  f"not write: {', '.join(foreign)}. Commit, stash or move them, then run it again.", file=err)
            result["applied"] = []
            return result, 3
        reset = _reset_patch_files(strata, patch_paths + [root / old for olds in RETIRED.values() for old in olds])
        if reset:
            notes.append(
                f"checkout carried a stale patch-series revision; reset "
                f"{len(reset)} patch-touched file(s) to the pinned tree")
            result = plan(strata, root, cuda=cuda, jobs=jobs)
            result["head"] = head
            result["notes"] = notes

    for entry in result["patches"]:
        if entry["state"] == "conflict":
            print(f"splice install strata: {entry['patch']} neither applies cleanly nor is "
                  "already applied — is the checkout clean at the pinned revision?", file=err)
            result["applied"] = []
            return result, 3

    applied: list[str] = []
    for entry in result["patches"]:
        if entry["state"] == "applied":
            continue
        # Re-detect when an earlier patch in this invocation just moved the
        # tree (handles redundant/identical patch fixtures cleanly).
        if applied:
            state = patch_state(strata, root / entry["patch"])
            entry["state"] = state
            if state == "applied":
                continue
            if state == "conflict":
                print(f"splice install strata: {entry['patch']} neither applies cleanly nor is "
                      "already applied — is the checkout clean at the pinned revision?", file=err)
                result["applied"] = applied
                return result, 3
        proc = _git(strata, "apply", str(root / entry["patch"]))
        if proc.returncode != 0:
            print(f"splice install strata: git apply {entry['patch']} failed: "
                  f"{(proc.stderr or proc.stdout).strip()[:400]}", file=err)
            result["applied"] = applied
            return result, 3
        applied.append(entry["patch"])
    result["applied"] = applied
    result["already_applied"] = (
        len(applied) == 0 and all(p["state"] == "applied" for p in result["patches"])
    )

    if not no_build:
        steps = result["commands"]
        if result["zig"]:
            steps = steps + [["zig", "build", "-Doptimize=ReleaseFast"]]
        cwds: list[Path | None] = [None, None, None] + (
            [root / "layer-splice/native/splice-core"] if result["zig"] else [])
        runner = run or (lambda argv, cwd, t: _default_run(argv, cwd, t, err=err))
        try:
            total = len(steps)
            for idx, (argv, cwd) in enumerate(zip(steps, cwds, strict=True), start=1):
                if err is not None:
                    print(
                        f"splice install strata: [{idx}/{total}] {' '.join(str(a) for a in argv)}",
                        file=err, flush=True,
                    )
                t0 = time.monotonic()
                runner(argv, cwd, BUILD_TIMEOUT_S)
                if err is not None:
                    print(
                        f"splice install strata: [{idx}/{total}] done ({time.monotonic() - t0:.1f}s)",
                        file=err, flush=True,
                    )
        except FileNotFoundError as exc:
            print(f"splice install strata: {exc.filename or argv[0]!r} not found — "
                  "cmake, make and (optionally) zig must be on PATH", file=err)
            return result, 4
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            print(f"splice install strata: build failed: {exc}", file=err)
            return result, 4
    elif result["zig"]:
        notes.append("--no-build: splice-core zig build skipped with the rest")
    if not result["zig"]:
        notes.append("zig not on PATH: splice-core was not rebuilt; install zig 0.17.1 "
                     "or build layer-splice/native/splice-core separately")
    return result, 0
