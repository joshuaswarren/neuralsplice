"""Async Tier-2 ANE worker polling SHM telemetry and publishing advisories."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import signal
import sys
import time
from pathlib import Path

from .ane_runtime import Tier2NeuralEngine
from .shm_bridge import TIER2_BACKEND_CPU_REF, Tier2Advisory, Tier2ShmClient
from .trajectories import AlertHysteresis

_STATE_VERSION = 2
_PERSIST_ENV = "SPLICE_NO_PERSIST"
_SAVE_EVERY = 32


def _persist_disabled() -> bool:
    return os.environ.get(_PERSIST_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def _state_root() -> Path:
    override = os.environ.get("SPLICE_STATE_DIR")
    if override:
        return Path(override)
    xdg = os.environ.get("XDG_STATE_HOME")
    if xdg:
        return Path(xdg) / "neuralsplice"
    return Path.home() / ".local" / "state" / "neuralsplice"


def _machine_id() -> str:
    try:
        mid = Path("/etc/machine-id").read_text().strip()
        if mid:
            return mid
    except OSError:
        pass
    return f"{platform.node()}:{platform.machine()}"


def default_state_path(package_dir: str | Path) -> Path:
    """Per-box Neural Conductor checkpoint keyed by hardware identity plus
    the compiled package contents, so a retrained package never inherits
    another model's runtime calibration."""
    pkg = Path(package_dir)
    h = hashlib.sha256(_machine_id().encode())
    meta = pkg / "tier2_package.json"
    if meta.is_file():
        h.update(meta.read_bytes())
    else:
        weights = pkg / "weights.npz"
        if weights.is_file():
            st = weights.stat()
            h.update(f"{st.st_size}:{st.st_mtime_ns}".encode())
    return _state_root() / f"conductor-{h.hexdigest()[:16]}.json"


def _atomic_write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(doc, separators=(",", ":")))
    os.replace(tmp, path)


def _load_model_engine(model_module: str | Path, backend: str):
    path = Path(model_module)
    spec = importlib.util.spec_from_file_location("tier2_model_plugin", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"--model-module: cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    create = getattr(mod, "create_engine", None)
    if not callable(create):
        raise ValueError(
            f"--model-module: {path} must define create_engine(backend=...)")
    engine = create(backend=backend)
    missing = [a for a in ("infer_snapshot", "backend_kind",
                         "jobs_per_inference", "close")
               if not hasattr(engine, a)]
    if missing:
        raise ValueError(
            f"--model-module: engine from {path} lacks {', '.join(missing)}")
    return engine


class Tier2Worker:
    def __init__(
        self,
        shm_path: str | Path,
        package_dir: str | Path | None = None,
        *,
        model_module: str | Path | None = None,
        backend: str = "auto",
        cadence_ms: float = 1.0,
        ttl_steps: int | None = None,
        state_path: str | Path | None = None,
        persist: bool = True,
    ) -> None:
        if (package_dir is None) == (model_module is None):
            raise ValueError("exactly one of package_dir or model_module")
        self.shm = Tier2ShmClient.open(shm_path, timeout_s=5.0)
        if model_module is not None:
            self.engine = _load_model_engine(model_module, backend)
        else:
            self.engine = Tier2NeuralEngine(package_dir, backend=backend)
        self.cadence_s = max(0.0001, cadence_ms / 1000.0)
        self.ttl_steps = ttl_steps or self.shm.default_ttl_steps
        self.last_telem_seq = 0
        self.last_step = 0
        self.epoch = 1
        self.hyst = AlertHysteresis(required_streak=2)
        self._processed = 0
        if state_path is not None:
            self.state_path = Path(state_path)
        elif persist and not _persist_disabled():
            self.state_path = default_state_path(package_dir)
        else:
            self.state_path = None
        if self.state_path is not None:
            self._load_state()
        self._hw_active = self.engine.backend_kind != TIER2_BACKEND_CPU_REF
        self.shm.set_worker_status(
            online=True,
            ane_hardware=self._hw_active,
        )

    def _load_state(self) -> None:
        """Restore the advisory epoch only. TemporalContext frames and
        last_step, and the hysteresis streak, are per-request evidence —
        TemporalContext is specified "never across requests" and the
        streak is re-armed by the first disjoint window after a restart,
        so persisting them either no-ops or leaks stale evidence into a
        fresh request. A missing, truncated or foreign-shaped file
        cold-starts; never partially restore."""
        try:
            doc = json.loads(self.state_path.read_text())
        except (OSError, ValueError):
            return
        if doc.get("version") != _STATE_VERSION:
            return
        epoch = doc.get("epoch")
        if isinstance(epoch, int) and epoch >= 1:
            self.epoch = epoch

    def _save_state(self) -> None:
        if self.state_path is None:
            return
        doc = {
            "version": _STATE_VERSION,
            "epoch": int(self.epoch),
        }
        try:
            _atomic_write_json(self.state_path, doc)
        except OSError as exc:
            print(f"tier2-worker: state checkpoint failed: {exc}", file=sys.stderr)

    def step_once(self) -> bool:
        snap = self.shm.read_telemetry_window()
        if snap is None or snap.telem_seq == self.last_telem_seq:
            return False
        adv = self.engine.infer_snapshot(snap, ttl_steps=self.ttl_steps, epoch=self.epoch)
        hw_now = self.engine.backend_kind != TIER2_BACKEND_CPU_REF
        if hw_now != self._hw_active:
            self._hw_active = hw_now
            self.shm.set_worker_status(online=True, ane_hardware=hw_now)
        # A new request resets valid_steps. Never combine evidence from disjoint windows.
        if self.last_step <= snap.latest_step - snap.valid_steps:
            self.hyst.streak = 0
        self.last_step = snap.latest_step
        gated_action = self.hyst.step(
            adv.spiral_prob_h8, adv.spiral_prob_h16, snap.draft_k_cur,
            snap.window_features, snap.valid_steps, snap.misses, snap.recurrence,
        )
        adv = Tier2Advisory(
            issued_step=adv.issued_step,
            valid_until_step=adv.valid_until_step,
            issued_timestamp_ns=adv.issued_timestamp_ns,
            ane_exec_us=adv.ane_exec_us,
            proactive_spiral_prob=adv.proactive_spiral_prob,
            spiral_prob_h8=adv.spiral_prob_h8,
            spiral_prob_h16=adv.spiral_prob_h16,
            preemptive_action=gated_action,
            recommended_moe_k=adv.recommended_moe_k,
            eq4_rescale_enabled=adv.eq4_rescale_enabled,
            eq4_alpha_hint=adv.eq4_alpha_hint,
            moe_difficulty_score=adv.moe_difficulty_score,
            recommended_phase_route=adv.recommended_phase_route,
            route_confidence=adv.route_confidence,
            backend_kind=adv.backend_kind,
            worker_alive_epoch=adv.worker_alive_epoch,
        )
        self.shm.publish_advisory(adv, increment_ane_jobs=self.engine.jobs_per_inference)
        self.last_telem_seq = snap.telem_seq
        self.epoch += 1
        self._processed += 1
        if self._processed % _SAVE_EVERY == 0:
            self._save_state()
        return True

    def run_loop(self, max_steps: int | None = None) -> int:
        processed = 0
        running = True

        def _stop(_sig: int, _frame: object) -> None:
            nonlocal running
            running = False

        prev_int = signal.signal(signal.SIGINT, _stop)
        prev_term = signal.signal(signal.SIGTERM, _stop)
        try:
            while running:
                if self.step_once():
                    processed += 1
                    if max_steps is not None and processed >= max_steps:
                        break
                else:
                    time.sleep(self.cadence_s)
        finally:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)
        return processed

    def close(self) -> None:
        self._save_state()
        try:
            self.shm.set_worker_status(online=False, ane_hardware=False)
        finally:
            self.engine.close()
            self.shm.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Neural Conductor ANE worker")
    ap.add_argument("--shm", required=True, help="Path to Tier2 SHM file")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pkg", help="Path to compiled Tier2 ANEC package dir")
    src.add_argument("--model-module",
                     help="Python file defining create_engine(backend=...) "
                          "(Seam-4 custom advisory model)")
    ap.add_argument("--backend", default="auto", choices=["auto", "ane", "hailo-usb", "cpu"])
    ap.add_argument("--cadence-ms", type=float, default=1.0)
    ap.add_argument("--max-inferences", type=int, default=None)
    ap.add_argument("--state", default=None,
                    help="Override the Neural Conductor checkpoint path "
                         "(default: ~/.local/state/neuralsplice/conductor-*.json)")
    ap.add_argument("--no-persist-state", action="store_true",
                    help="Disable runtime state persistence (also SPLICE_NO_PERSIST=1)")
    args = ap.parse_args(argv)

    w = Tier2Worker(args.shm, args.pkg, model_module=args.model_module,
                    backend=args.backend, cadence_ms=args.cadence_ms,
                    state_path=args.state, persist=not args.no_persist_state)
    try:
        n = w.run_loop(max_steps=args.max_inferences)
        print(f"tier2-worker: processed={n} backend={w.engine.backend_kind}")
    finally:
        w.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
