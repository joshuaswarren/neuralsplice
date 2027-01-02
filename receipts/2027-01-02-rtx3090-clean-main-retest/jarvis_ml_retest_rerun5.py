#!/usr/bin/env python3
"""G33 re-run phase v3 (collision-proof).

Layout (see COORDINATION-G33.md):
- Arms run into OUT_ROOT/matrix-main/ (this lane's private dir).
- OUT_ROOT/matrix/ stays the shared view: per-arm symlinks into matrix-main/
  plus any arm another lane writes directly into matrix/ (their hardcoded
  path). A foreign `rmtree(matrix/Q4-B1)` then only removes a symlink, never
  a live arm folder.
- Before the check, missing symlinks are re-created so the check always sees
  all six arms.
- Evidence snapshot (rollup + logs) is copied to OUT_ROOT/receipt-snapshot-<ts>/
  immediately after the check/gate so later foreign rmtree cannot destroy it.

qwen38-server.service is paused only while foreign holders are clear, and is
ALWAYS restored in finally with HTTP 200 verification. remnic.service and
remnic-worker.service stay untouched.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO = Path("/home/joshuawarren/scratch/ns-main-retest-20270102")
LLAMA_BIN = Path("/home/joshuawarren/scratch/ns-main-llama-src/build-ls/bin")
MODELS = Path("/home/joshuawarren/scratch/ns-main-models")
OUT_ROOT = Path("/home/joshuawarren/scratch/rtx3090-retest-20270102")
MATRIX_MINE = OUT_ROOT / "matrix-main"
MATRIX_SHARED = OUT_ROOT / "matrix"
GATE_OUT = OUT_ROOT / "strata-3090-gate"
PACK = MODELS / "qwen4-dflash2-q8-clean.pack"
SUMMARY_JSON = OUT_ROOT / "rerun5-summary.json"
ALL_ARMS = ("Q4-A1", "Q4-B1", "Native-A1", "Native-B1", "DFlash2-A1", "DFlash2-B1")
QWEN38_BIN = "/opt/jarvis-ml/llama.cpp/build/bin/llama-server"
POLITE_WAIT_S = 7200


def ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{ts()}] {msg}", flush=True)


def check_http_200(url: str, timeout: float = 5.0) -> bool:
    try:
        with urllib.request.urlopen(urllib.request.Request(url), timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def compute_apps() -> list[tuple[str, str, str]]:
    p = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False,
    )
    out = []
    for line in p.stdout.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3 and parts[1].isdigit():
            out.append((parts[0], parts[1], parts[2]))
    return out


def gpu_busy_mib() -> int:
    return sum(int(m) for _, m, _ in compute_apps())


def foreign_busy_mib() -> int:
    """VRAM held by anything except the qwen38-server production binary."""
    return sum(int(m) for _, m, name in compute_apps() if QWEN38_BIN not in name)


def run_step(name: str, cmd: list[str], env: dict[str, str], cwd: Path, log_file: Path) -> dict:
    log(f"=== STEP {name}: {' '.join(cmd)} ===")
    t0 = time.monotonic()
    with log_file.open("w", encoding="utf-8") as lf:
        p = subprocess.run(cmd, cwd=str(cwd), env=env, stdout=lf, stderr=subprocess.STDOUT)
    elapsed = round(time.monotonic() - t0, 2)
    tail = "\n".join(log_file.read_text(errors="replace").splitlines()[-30:])
    log(f"=== STEP {name} FINISHED: rc={p.returncode} elapsed={elapsed}s ===")
    return {"name": name, "cmd": cmd, "rc": p.returncode, "elapsed_s": elapsed, "log": str(log_file), "tail": tail}


def restore_qwen38() -> dict:
    log("=== RESTORING qwen38-server.service ===")
    p = subprocess.run(["sudo", "systemctl", "start", "qwen38-server.service"], capture_output=True, text=True)
    log(f"systemctl start qwen38-server.service rc={p.returncode} stderr={p.stderr.strip()}")
    deadline = time.monotonic() + 300.0
    ok_8091 = False
    ok_18092 = False
    while time.monotonic() < deadline:
        ok_8091 = check_http_200("http://127.0.0.1:8091/health", timeout=3.0)
        ok_18092 = check_http_200("http://127.0.0.1:18092/v1/models", timeout=3.0)
        if ok_8091 and ok_18092:
            break
        log(f"Waiting for qwen38 recovery: 8091/health={ok_8091} 18092/models={ok_18092}")
        time.sleep(3.0)
    remnic_active = subprocess.run(["systemctl", "is-active", "remnic.service"], capture_output=True, text=True).stdout.strip()
    worker_active = subprocess.run(["systemctl", "is-active", "remnic-worker.service"], capture_output=True, text=True).stdout.strip()
    smi = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name", "--format=csv,noheader"],
        capture_output=True, text=True,
    ).stdout.strip()
    log(f"Restore complete: 8091={ok_8091} 18092={ok_18092} remnic={remnic_active} worker={worker_active}")
    return {
        "start_rc": p.returncode,
        "health_8091_200": ok_8091,
        "models_18092_200": ok_18092,
        "remnic_service": remnic_active,
        "remnic_worker_service": worker_active,
        "nvidia_compute_apps": smi.splitlines(),
    }


def missing_arms() -> list[str]:
    """Arms with no successful result.json in either matrix-main or the shared view."""
    out = []
    for arm in ALL_ARMS:
        found = False
        for base in (MATRIX_MINE, MATRIX_SHARED):
            res = base / arm / "result.json"
            if res.is_file():
                try:
                    if not json.loads(res.read_text()).get("error"):
                        found = True
                except (OSError, ValueError):
                    pass
        if not found:
            out.append(arm)
    return out


def relink_shared() -> list[str]:
    """Make matrix/<arm> a symlink to matrix-main/<arm> for every arm I hold."""
    MATRIX_SHARED.mkdir(exist_ok=True)
    linked = []
    for arm in ALL_ARMS:
        mine = MATRIX_MINE / arm
        link = MATRIX_SHARED / arm
        if mine.is_dir() and not link.exists():
            link.symlink_to(f"../matrix-main/{arm}", target_is_directory=True)
            linked.append(arm)
    return linked


def snapshot() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = OUT_ROOT / f"receipt-snapshot-{stamp}"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("matrix_check.log", "strata_gate.log", "matrix_rerun5.log", "rerun4.log"):
        src = OUT_ROOT / name
        if src.is_file():
            shutil.copy2(src, dest / name)
    if GATE_OUT.is_dir():
        shutil.copytree(GATE_OUT, dest / "strata-3090-gate", dirs_exist_ok=True)
    rollup = OUT_ROOT / "g33_rollup2.py"
    if rollup.is_file():
        subprocess.run([sys.executable, str(rollup), str(dest)], capture_output=True, text=True)
    log(f"Evidence snapshot written to {dest}")
    return dest


def main() -> int:
    summary: dict = {"started_utc": ts(), "repo": str(REPO), "pack": str(PACK)}
    stopped_qwen38 = False

    def on_sig(signum, _frame):
        log(f"Received signal {signum}; unwinding to restore qwen38-server.service")
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, on_sig)
    signal.signal(signal.SIGINT, on_sig)

    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO), capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=str(REPO), capture_output=True, text=True, check=True).stdout.strip()
        summary["git_head"] = head
        summary["git_dirty"] = bool(dirty)
        log(f"Repo HEAD={head} dirty={bool(dirty)}")
        if dirty:
            raise RuntimeError(f"Refusing to run on dirty tree: {dirty}")
        if not PACK.is_file():
            raise RuntimeError(f"DF2P pack missing: {PACK}")

        MATRIX_MINE.mkdir(parents=True, exist_ok=True)
        moved = []
        for arm in ALL_ARMS:
            d = MATRIX_MINE / arm
            res = d / "result.json"
            if d.is_dir() and res.is_file():
                try:
                    if json.loads(res.read_text()).get("error"):
                        dest = OUT_ROOT / f"failed-attempt3-{arm}"
                        if dest.exists():
                            raise RuntimeError(f"refusing to overwrite {dest}")
                        shutil.move(str(d), str(dest))
                        moved.append(arm)
                except (OSError, ValueError):
                    pass
        if moved:
            log(f"Moved failed arm dirs aside: {moved}")
        arms = missing_arms()
        summary["moved"] = moved
        summary["arms_to_run"] = arms
        log(f"Arms still missing a successful result: {arms or 'none'}")
        already = [a for a in ALL_ARMS if a not in arms]
        summary["arms_already_green"] = already
        log(f"Arms already green (theirs or mine): {already}")

        if arms:
            log("Waiting for foreign GPU users to clear (qwen38-server itself is ours to pause)...")
            deadline = time.monotonic() + POLITE_WAIT_S
            last_seen = ""
            while foreign_busy_mib() > 1024:
                apps = "; ".join(f"pid {pid} {mib} MiB {name.split('/')[-1][:40]}" for pid, mib, name in compute_apps())
                if apps != last_seen:
                    log(f"Card busy (foreign): {apps}")
                    last_seen = apps
                if time.monotonic() > deadline:
                    raise RuntimeError("card still busy after the polite wait; giving up without touching qwen38")
                time.sleep(30.0)
            log(f"Foreign holders clear; stopping qwen38-server.service "
                "(remnic.service & remnic-worker.service stay untouched)...")
            p_stop = subprocess.run(["sudo", "systemctl", "stop", "qwen38-server.service"], capture_output=True, text=True)
            stopped_qwen38 = p_stop.returncode == 0
            summary["qwen38_stop_rc"] = p_stop.returncode
            log(f"systemctl stop qwen38-server.service rc={p_stop.returncode}")
            for _ in range(180):
                if gpu_busy_mib() <= 1024:
                    break
                time.sleep(1.0)
            summary["vram_before_rerun_mib"] = gpu_busy_mib()
            log(f"GPU VRAM before re-run: {summary['vram_before_rerun_mib']} MiB")

            env = os.environ.copy()
            env["PATH"] = f"{REPO / '.venv/bin'}:/home/joshuawarren/scratch/ns-main-llama-src/build-ls/bin:{REPO / 'layer-splice/native'}:/home/joshuawarren/scratch/zig-0.17.1:{env.get('PATH', '')}"
            venv_py = str(REPO / ".venv/bin/python")
            run_cmd = [
                venv_py, "tools/verify_rtx3090_matrix.py", "run",
                "--out", str(MATRIX_MINE),
                "--arms", ",".join(arms),
                "--strata", str(MODELS / "Qwen4-35B-A3B-Compact.strata"),
                "--gguf", str(MODELS / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"),
                "--dflash2", str(PACK),
                "--tokenizer", str(MODELS / "tokenizer.json"),
                "--worker-bin", "layer-splice/native/ls-worker-strata-q4",
                "--splice-core", "layer-splice/native/splice-core/zig-out/bin/splice-core",
            ]
            summary["matrix_rerun5"] = run_step("matrix_rerun5", run_cmd, env, REPO, OUT_ROOT / "matrix_rerun5.log")

        linked = relink_shared()
        summary["relinted"] = linked
        log(f"Re-linked shared view for: {linked}")

        env2 = os.environ.copy()
        env2["PATH"] = f"{REPO / '.venv/bin'}:/home/joshuawarren/scratch/ns-main-llama-src/build-ls/bin:{REPO / 'layer-splice/native'}:/home/joshuawarren/scratch/zig-0.17.1:{env2.get('PATH', '')}"
        check_cmd = [str(REPO / ".venv/bin/python"), "tools/verify_rtx3090_matrix.py", "check", str(MATRIX_SHARED)]
        summary["matrix_check"] = run_step("matrix_check", check_cmd, env2, REPO, OUT_ROOT / "matrix_check.log")

        if arms:
            gate_cmd = [
                "flock", "/tmp/opus-ns-3090.lock",
                str(REPO / ".venv/bin/python"), "/home/joshuawarren/scratch/g33-gate-tool/verify_strata_3090.py",
                "--repo", ".",
                "--model", str(MODELS / "Qwen4-35B-A3B-Compact.strata"),
                "--prompts", "receipts/2026-12-17-gb10-strata-mtp-panel/strata-prompts.txt",
                "--splice-core", "layer-splice/native/splice-core/zig-out/bin/splice-core",
                "--worker-bin", "layer-splice/native/ls-worker-strata-q4",
                "--tokenizer", str(MODELS / "tokenizer.json"),
                "--out", str(GATE_OUT),
            ]
            summary["strata_gate"] = run_step("strata_gate", gate_cmd, env2, REPO, OUT_ROOT / "strata_gate.log")

        summary["snapshot"] = str(snapshot())
    except Exception as exc:
        summary["fatal_error"] = f"{type(exc).__name__}: {exc}"
        log(f"FATAL: {summary['fatal_error']}")
        with contextlib_suppress():
            summary["snapshot"] = str(snapshot())
    finally:
        if stopped_qwen38:
            summary["restore"] = restore_qwen38()
        else:
            log("qwen38-server.service was never stopped; nothing to restore.")
        summary["finished_utc"] = ts()
        SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        log(f"Wrote summary to {SUMMARY_JSON}")
    return 0


class contextlib_suppress:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return True


if __name__ == "__main__":
    raise SystemExit(main())
