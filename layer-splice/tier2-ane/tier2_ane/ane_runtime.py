"""Live Apple Silicon ANE runtime (via libane_python.so) + CPU reference fallback."""

from __future__ import annotations

import ctypes
import fcntl
import json
import os
import stat
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .hailo import HailoConductorBackend, HailoUnavailable, hailo_usb_available
from .model import INPUT_DIM, OUT_LOGITS, TemporalContext, TemporalNeuralController, featurize_batch, sigmoid, softmax
from .shm_bridge import (
    TIER2_ACTION_NONE,
    TIER2_BACKEND_APPLE_ANE_H13,
    TIER2_BACKEND_APPLE_ANE_H14,
    TIER2_BACKEND_CPU_REF,
    TIER2_BACKEND_HAILO_10H_USB,
    TIER2_ROUTE_DUAL_QUANT_SPLIT,
    TIER2_ROUTE_KEEP_CURRENT,
    TIER2_ROUTE_XKV_PREFILL_OFFLOAD,
    Tier2Advisory,
    Tier2TelemetrySnapshot,
)
from .trajectories import decide_cost_veto, decide_preemptive_action

DEFAULT_LOCK_PATH = "/var/tmp/ane-run.lock"
DEFAULT_ACCEL_DEV = "/dev/accel/accel0"
CANDIDATE_LIBANE = [
    os.environ.get("H13_LIBANE_LIBRARY", ""),
    os.environ.get("LIBANE_PYTHON_SO", ""),
    "/usr/lib/libane_python.so",
    str(Path.home() / "src/omarchy-ane/bindings/python/dylib/libane_python.so"),
]


def find_libane_python() -> Path | None:
    for cand in CANDIDATE_LIBANE:
        if cand and Path(cand).is_file():
            return Path(cand)
    return None


def ane_device_available(dev_path: str = DEFAULT_ACCEL_DEV) -> bool:
    return Path(dev_path).exists() and find_libane_python() is not None


def _held_lock_fd(lock_path: str = DEFAULT_LOCK_PATH) -> int | None:
    env = os.environ.get("ANE_LOCK_HELD_FD", "")
    if not (env.isascii() and env.isdigit()):
        return None
    try:
        held = os.fstat(int(env))
        lock = os.stat(lock_path)
    except OSError:
        return None
    if not stat.S_ISREG(held.st_mode):
        return None
    if held.st_dev != lock.st_dev or held.st_ino != lock.st_ino:
        return None
    return int(env)


def read_ane_sysfs_stats() -> dict[str, int] | None:
    p = Path("/sys/class/accel/accel0/device/ane_stats")
    if not p.is_file():
        return None
    out: dict[str, int] = {}
    for line in p.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            out[parts[0]] = int(parts[1])
    return out


def read_agx_gpu_stats() -> dict[str, int] | None:
    for card in sorted(Path("/sys/class/drm").glob("card*/device/agx_stats")):
        out: dict[str, int] = {}
        for line in card.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].lstrip("-").isdigit():
                out[parts[0]] = int(parts[1])
        mem_file = card.parent / "gpu_memory"
        if mem_file.is_file():
            for line in mem_file.read_text().splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1].lstrip("-").isdigit():
                    out[f"mem_{parts[0]}"] = int(parts[1])
        return out
    return None


class _LibANEBinding:
    def __init__(self, lib_path: Path, device_idx: int = 0) -> None:
        self.device_idx = device_idx
        self.lib = ctypes.CDLL(os.fspath(lib_path), use_errno=True)
        ptr = ctypes.c_void_p
        self._init = self.lib.pyane_init
        self._init.restype = ptr
        self._init.argtypes = [ctypes.c_char_p, ctypes.c_int]
        self._free = self.lib.pyane_free
        self._free.restype = ctypes.c_int
        self._free.argtypes = [ptr]
        self._src_size = getattr(self.lib, "__ane_src_size")
        self._src_size.restype = ctypes.c_uint64
        self._src_size.argtypes = [ptr, ctypes.c_uint32]
        self._dst_size = getattr(self.lib, "__ane_dst_size")
        self._dst_size.restype = ctypes.c_uint64
        self._dst_size.argtypes = [ptr, ctypes.c_uint32]
        self._send = getattr(self.lib, "__ane_send")
        self._send.restype = None
        self._send.argtypes = [ptr, ptr, ctypes.c_uint32]
        self._read = getattr(self.lib, "__ane_read")
        self._read.restype = None
        self._read.argtypes = [ptr, ptr, ctypes.c_uint32]
        self._exec = self.lib.ane_exec
        self._exec.restype = ctypes.c_int
        self._exec.argtypes = [ptr]


def _make_surface_view(buf: ctypes.Array[ctypes.c_char], nchw: list[int] | None, count: int) -> np.ndarray:
    """Return a float16 1D numpy view honoring H13/H14 nchw row-stride layout."""
    raw = np.frombuffer(buf, dtype=np.float16)
    if not nchw or len(nchw) < 6:
        return raw[:count]
    if nchw == [1, 1, 64, 1024, 131072, 2048] and raw.size == 65536:
        return raw.reshape(64, 1024)
    width = int(nchw[3])
    row_bytes = int(nchw[5])
    if width == count and row_bytes == count * 2:
        return raw[:count]
    if width == 1 and row_bytes >= 2:
        step = row_bytes // 2
        return raw[::step][:count]
    raise RuntimeError(f"Unsupported ANE surface layout nchw={nchw} for count={count}")


class _PreparedStage:
    def __init__(
        self,
        binding: _LibANEBinding,
        anec_path: Path,
        expected_in: int,
        expected_out: int,
        in_nchw: list[int] | None = None,
        out_nchw: list[int] | None = None,
    ) -> None:
        self.binding = binding
        self.handle = binding._init(os.fsencode(anec_path), binding.device_idx)
        if not self.handle:
            err = ctypes.get_errno()
            raise RuntimeError(f"pyane_init failed for {anec_path}: errno={err} ({os.strerror(err)})")
        s_sz = int(binding._src_size(self.handle, 0))
        d_sz = int(binding._dst_size(self.handle, 0))
        if s_sz != expected_in or d_sz != expected_out:
            binding._free(self.handle)
            self.handle = None
            raise RuntimeError(
                f"Surface mismatch for {anec_path}: got ({s_sz}, {d_sz}), expected ({expected_in}, {expected_out})"
            )
        self.in_buf = ctypes.create_string_buffer(s_sz)
        self.out_buf = ctypes.create_string_buffer(d_sz)
        self.in_view = _make_surface_view(self.in_buf, in_nchw, INPUT_DIM)
        self.out_view = _make_surface_view(self.out_buf, out_nchw, INPUT_DIM)

    def run(self) -> None:
        self.binding._send(self.handle, self.in_buf, 0)
        rc = self.binding._exec(self.handle)
        if rc != 0:
            raise RuntimeError(f"ane_exec failed with rc={rc}")
        self.binding._read(self.handle, self.out_buf, 0)

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.binding._free(self.handle)
            self.handle = None


@dataclass
class InferenceResult:
    logits: np.ndarray  # (8,) float32
    spiral_prob_h8: float
    spiral_prob_h16: float
    proactive_spiral_prob: float
    preemptive_action: int
    recommended_moe_k: int
    eq4_rescale_enabled: bool
    eq4_alpha_hint: float
    moe_difficulty_score: float
    recommended_phase_route: int
    route_confidence: float
    exec_us: float
    backend_kind: int
    ane_jobs_executed: int


_INPROC_LOCK_GUARD = threading.Lock()
_INPROC_LOCKS: dict[tuple[int, int], tuple[int, int]] = {}


def _acquire_inproc_flock(lock_path: str) -> tuple[tuple[int, int], int] | None:
    if _held_lock_fd(lock_path) is not None:
        return None
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    st = os.fstat(fd)
    key = (st.st_dev, st.st_ino)
    with _INPROC_LOCK_GUARD:
        if key in _INPROC_LOCKS:
            held_fd, cnt = _INPROC_LOCKS[key]
            _INPROC_LOCKS[key] = (held_fd, cnt + 1)
            os.close(fd)
            return key, held_fd
    # Acquire flock outside the thread mutex so other threads are not blocked waiting
    fcntl.flock(fd, fcntl.LOCK_EX)
    with _INPROC_LOCK_GUARD:
        if key in _INPROC_LOCKS:
            held_fd, cnt = _INPROC_LOCKS[key]
            _INPROC_LOCKS[key] = (held_fd, cnt + 1)
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
            return key, held_fd
        _INPROC_LOCKS[key] = (fd, 1)
        return key, fd


def _release_inproc_flock(key: tuple[int, int] | None) -> None:
    if key is None:
        return
    with _INPROC_LOCK_GUARD:
        entry = _INPROC_LOCKS.get(key)
        if entry is None:
            return
        fd, cnt = entry
        if cnt > 1:
            _INPROC_LOCKS[key] = (fd, cnt - 1)
            return
        del _INPROC_LOCKS[key]
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


class Tier2NeuralEngine:
    """Run Neural Conductor on Apple ANE, Hailo-10H USB, or its matched CPU reference."""

    def __init__(
        self,
        package_dir: str | Path,
        *,
        backend: str = "auto",
        device_idx: int = 0,
        lock_path: str = DEFAULT_LOCK_PATH,
        hailo_device_id: str | None = None,
        hailo_timeout_ms: int = 50,
        hailo_rt: object | None = None,
    ) -> None:
        if backend not in ("auto", "ane", "hailo-usb", "cpu"):
            raise ValueError(f"unsupported Tier-2 backend {backend!r}; expected auto, ane, hailo-usb, or cpu")
        self.package_dir = Path(package_dir)
        meta_path = self.package_dir / "tier2_package.json"
        if meta_path.is_file():
            self.pkg_meta = json.loads(meta_path.read_text())
            self.model = TemporalNeuralController.load(self.package_dir / self.pkg_meta["weights"])
        else:
            self.pkg_meta = None
            self.model = TemporalNeuralController.load(self.package_dir / "weights.npz")

        self.history = TemporalContext()
        self._stages: list[_PreparedStage] = []
        self._lock_key: tuple[int, int] | None = None
        self._hailo_ctx: object | None = None
        self._hailo_project = None
        self.backend_kind = TIER2_BACKEND_CPU_REF

        want_ane = backend == "ane" or (backend == "auto" and ane_device_available() and self.pkg_meta is not None)
        if want_ane:
            if self.pkg_meta is None:
                raise RuntimeError(f"Missing tier2_package.json in {self.package_dir}")
            lib_path = find_libane_python()
            if lib_path is None or not Path(DEFAULT_ACCEL_DEV).exists():
                raise RuntimeError("Apple ANE device or libane_python.so unavailable")
            acquired = _acquire_inproc_flock(lock_path)
            if acquired is not None:
                self._lock_key = acquired[0]
            binding = _LibANEBinding(lib_path, device_idx=device_idx)
            try:
                stages = ("temporal",) if self.model.temporal else ("layer1", "layer2", "head")
                for st_name in stages:
                    st_info = self.pkg_meta["stages"][st_name]
                    in_nchw = st_info.get("in_nchw")
                    out_nchw = st_info.get("out_nchw")
                    if in_nchw is None or out_nchw is None:
                        st_man = json.loads((self.package_dir / st_name / "manifest.json").read_text())["programs"][0]
                        in_nchw = st_man["inputs"][0].get("nchw")
                        out_nchw = st_man["outputs"][0].get("nchw")
                    self._stages.append(
                        _PreparedStage(
                            binding,
                            self.package_dir / st_info["anec"],
                            int(st_info["in_bytes"]),
                            int(st_info["out_bytes"]),
                            in_nchw=in_nchw,
                            out_nchw=out_nchw,
                        )
                    )
            except BaseException:
                self.close()
                raise
            target = self.pkg_meta.get("target", "H13")
            self.backend_kind = (
                TIER2_BACKEND_APPLE_ANE_H14 if target == "H14" else TIER2_BACKEND_APPLE_ANE_H13
            )
            return

        has_hailo_pack = (self.package_dir / "tile.hef").is_file() and (self.package_dir / "tile.json").is_file()
        if self.model.temporal is not None:
            if backend == "hailo-usb":
                raise HailoUnavailable(
                    "hailo-usb backend does not support temporal Tier-2 packages"
                )
            return
        want_hailo = backend == "hailo-usb" or (
            backend == "auto" and has_hailo_pack and hailo_usb_available(rt=hailo_rt)
        )
        if want_hailo:
            if not has_hailo_pack:
                raise RuntimeError(f"Missing Hailo policy pack (tile.hef + tile.json) in {self.package_dir}")
            hailo_backend = HailoConductorBackend(
                self.package_dir,
                device_id=hailo_device_id,
                timeout_ms=hailo_timeout_ms,
                rt=hailo_rt,
            )
            weights_f16 = np.ascontiguousarray(self.model.W1.T, dtype=np.float16)
            ctx = hailo_backend.resident(weights_f16, 0, 0)
            try:
                self._hailo_project = ctx.__enter__()
                self._hailo_ctx = ctx
                self.backend_kind = TIER2_BACKEND_HAILO_10H_USB
            except (HailoUnavailable, OSError, ValueError, RuntimeError):
                if backend == "hailo-usb":
                    raise
                self._hailo_project = None
                self._hailo_ctx = None

    def _release_hailo(self) -> None:
        ctx, self._hailo_ctx = self._hailo_ctx, None
        self._hailo_project = None
        if ctx is not None:
            ctx.__exit__(None, None, None)

    def close(self) -> None:
        self._release_hailo()
        for st in self._stages:
            st.close()
        self._stages.clear()
        _release_inproc_flock(self._lock_key)
        self._lock_key = None

    @property
    def jobs_per_inference(self) -> int:
        if self._hailo_project is not None:
            return 1
        return len(self._stages)

    def __enter__(self) -> Tier2NeuralEngine:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def forward_vector(self, x_vec: np.ndarray) -> tuple[np.ndarray, float, int]:
        """Run single (256,) vector through ANE, Hailo-10H USB, or CPU reference."""
        x_f16 = np.asarray(x_vec, dtype=np.float16)
        if self._hailo_project is not None and not self.model.temporal:
            t0 = time.perf_counter_ns()
            try:
                z1 = self._hailo_project(x_f16)
                h1 = np.maximum(np.asarray(z1, dtype=np.float32), 0.0)
                h2 = np.maximum(h1 @ self.model.W2.T, 0.0)
                logits = (h2 @ self.model.W3.T)[:OUT_LOGITS].astype(np.float32, copy=False)
                t1 = time.perf_counter_ns()
                return logits, (t1 - t0) / 1000.0, 1
            except (TimeoutError, OSError, RuntimeError, HailoUnavailable, ValueError):
                # Fail open cleanly to CPU without stalling Tier-1 or breaking parity.
                self._release_hailo()
                self.backend_kind = TIER2_BACKEND_CPU_REF
        if self._stages and not self.model.temporal:
            s1, s2, s3 = self._stages
            s1.in_view[:] = x_f16
            t0 = time.perf_counter_ns()
            s1.run()
            s2.in_view[:] = s1.out_view
            s2.run()
            s3.in_view[:] = s2.out_view
            s3.run()
            t1 = time.perf_counter_ns()
            logits = np.array(s3.out_view[:OUT_LOGITS], dtype=np.float32)
            return logits, (t1 - t0) / 1000.0, 3

        t0 = time.perf_counter_ns()
        logits, _ = self.model.forward_raw(x_f16.astype(np.float32)[None, :], quantize_fp16=False)
        t1 = time.perf_counter_ns()
        return logits[0], (t1 - t0) / 1000.0, 0

    def _project(self, pairs: np.ndarray) -> np.ndarray:
        if self._stages:
            stage, = self._stages
            stage.in_view[:] = pairs
            stage.run()
            return stage.out_view.astype(np.float32)
        h = pairs @ self.model.temporal.projection.T
        return np.maximum(h, 0, out=h)

    def infer_window(
        self,
        window_features: np.ndarray,
        aux_meta: np.ndarray,
        *,
        draft_k_cur: int = 4,
        moe_k_train: int = 8,
        step: int = 0,
        valid: int = 16,
        misses: int = 0,
        recurrence: int = 0,
        cycle_progress: float = 0.0,
        margin_min: float | None = None,
    ) -> InferenceResult:
        start = time.perf_counter_ns()
        x = featurize_batch(
            window_features[None, :, :],
            aux_meta[None, :],
            self.model.feat_mean,
            self.model.feat_std,
        )[0]
        logits, exec_us, ane_jobs = self.forward_vector(x)
        veto_prob = 0.0
        if block := self.model.temporal:
            self.history.update(window_features, step, valid)
            pairs = block.encode(self.history.frames, aux_meta, misses, recurrence, cycle_progress)
            proj = self._project(pairs)
            logits = block.decode(proj, logits)
            if (vl := block.veto_logit(proj)) is not None:
                veto_prob = float(sigmoid(np.array([vl]))[0])
            ane_jobs = len(self._stages)
            exec_us = (time.perf_counter_ns() - start) / 1000
        p_h8 = float(sigmoid(logits[0:1])[0])
        p_h16 = float(sigmoid(logits[1:2])[0])
        proactive_prob = max(p_h8, p_h16)
        preempt = decide_preemptive_action(p_h8, p_h16, draft_k_cur)
        # The learned causal veto is strictly stronger than the heuristic spiral
        # actions when it fires: it targets a losing proposal path, not a hazard.
        # Live margin lever: the draft's per-proposal confidence floor, when the
        # engine supplies it (margin_last), gates a losing speculative round.
        if (veto_act := decide_cost_veto(veto_prob, draft_k_cur,
                                       margin_min)) != TIER2_ACTION_NONE:
            preempt = veto_act

        moe_probs = softmax(logits[2:5])
        moe_cls = int(np.argmax(moe_probs))
        rec_k = (4, 8, 16)[moe_cls]
        eq4_en = rec_k != moe_k_train
        # Calibrated alpha hint for router fast path (actual per-token Eq. 4 alpha uses token probs)
        alpha_hint = 1.0 if not eq4_en else (0.79 if rec_k < moe_k_train else 1.05)
        diff_score = float(moe_probs[2] + 0.5 * moe_probs[1])

        route_probs = softmax(logits[5:8])
        route_cls = int(np.argmax(route_probs))
        route_enum = (
            TIER2_ROUTE_KEEP_CURRENT,
            TIER2_ROUTE_XKV_PREFILL_OFFLOAD,
            TIER2_ROUTE_DUAL_QUANT_SPLIT,
        )[route_cls]
        route_conf = float(route_probs[route_cls])

        return InferenceResult(
            logits=logits,
            spiral_prob_h8=p_h8,
            spiral_prob_h16=p_h16,
            proactive_spiral_prob=proactive_prob,
            preemptive_action=preempt,
            recommended_moe_k=rec_k,
            eq4_rescale_enabled=eq4_en,
            eq4_alpha_hint=alpha_hint,
            moe_difficulty_score=diff_score,
            recommended_phase_route=route_enum,
            route_confidence=route_conf,
            exec_us=exec_us,
            backend_kind=self.backend_kind,
            ane_jobs_executed=ane_jobs,
        )

    def infer_snapshot(self, snap: Tier2TelemetrySnapshot, *, ttl_steps: int, epoch: int) -> Tier2Advisory:
        aux = np.array(
            [
                snap.vram_pressure,
                snap.kv_occupancy,
                min(1.0, snap.prompt_tokens / 8192.0),
                float(snap.hardware_flags) / 7.0,
            ],
            dtype=np.float32,
        )
        res = self.infer_window(
            snap.window_features,
            aux,
            draft_k_cur=snap.draft_k_cur,
            moe_k_train=snap.moe_k_train if snap.moe_k_train > 0 else 8,
            step=snap.latest_step, valid=snap.valid_steps,
            misses=snap.misses, recurrence=snap.recurrence, cycle_progress=snap.cycle_progress,
            margin_min=(min(snap.margin_last) if snap.margin_proposals_n
                        and snap.margin_last else None),
        )
        return Tier2Advisory(
            issued_step=snap.latest_step,
            valid_until_step=snap.latest_step + max(1, ttl_steps),
            issued_timestamp_ns=time.monotonic_ns(),
            ane_exec_us=res.exec_us,
            proactive_spiral_prob=res.proactive_spiral_prob,
            spiral_prob_h8=res.spiral_prob_h8,
            spiral_prob_h16=res.spiral_prob_h16,
            preemptive_action=res.preemptive_action,
            recommended_moe_k=res.recommended_moe_k,
            eq4_rescale_enabled=res.eq4_rescale_enabled,
            eq4_alpha_hint=res.eq4_alpha_hint,
            moe_difficulty_score=res.moe_difficulty_score,
            recommended_phase_route=res.recommended_phase_route,
            route_confidence=res.route_confidence,
            backend_kind=res.backend_kind,
            worker_alive_epoch=epoch,
        )
