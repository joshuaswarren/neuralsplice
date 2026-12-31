"""Lock-free shared-memory control plane matching include/tier2_shm.h."""

from __future__ import annotations

import ctypes
import mmap
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

TIER2_SHM_MAGIC = 0x5432414E
TIER2_SHM_ABI_VERSION = 1
TIER2_WINDOW_STEPS = 16
TIER2_FEATURE_DIM = 8
TIER2_SHM_BYTES = 4096

TIER2_HDR_FLAG_WORKER_ONLINE = 1 << 0
TIER2_HDR_FLAG_ANE_HARDWARE = 1 << 1

TIER2_HW_XKV_PREFILL_NODE = 1 << 0
TIER2_HW_DUAL_QUANT_DECODE = 1 << 1
TIER2_HW_LOW_VRAM_OFFLOAD = 1 << 2

TIER2_ACTION_NONE = 0
TIER2_ACTION_ADJUST_SAMPLING = 1
TIER2_ACTION_DISABLE_SPEC = 2
TIER2_ACTION_ANCHOR_CHECKPOINT = 3
TIER2_ACTION_ESCALATE_PRECISION = 4

TIER2_ROUTE_KEEP_CURRENT = 0
TIER2_ROUTE_XKV_PREFILL_OFFLOAD = 1
TIER2_ROUTE_DUAL_QUANT_SPLIT = 2
TIER2_ROUTE_FALLBACK_MONOLITH = 3

TIER2_BACKEND_NONE = 0
TIER2_BACKEND_CPU_REF = 1
TIER2_BACKEND_APPLE_ANE_H13 = 2
TIER2_BACKEND_APPLE_ANE_H14 = 3
TIER2_BACKEND_APPLE_COREML_ANE = 4
TIER2_BACKEND_HAILO_10H_USB = 5


class Tier2ShmHeader(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("window_steps", ctypes.c_uint32),
        ("feature_dim", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("default_ttl_steps", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint8 * 40),
    ]


class Tier2TelemetrySlot(ctypes.Structure):
    _fields_ = [
        ("telem_seq", ctypes.c_uint64),
        ("latest_step", ctypes.c_uint64),
        ("latest_timestamp_ns", ctypes.c_uint64),
        ("draft_k_cur", ctypes.c_uint32),
        ("moe_k_train", ctypes.c_uint32),
        ("vram_pressure", ctypes.c_float),
        ("kv_occupancy", ctypes.c_float),
        ("prompt_tokens", ctypes.c_uint32),
        ("hardware_flags", ctypes.c_uint32),
        ("valid_steps", ctypes.c_uint32),
        ("misses", ctypes.c_uint32),
        ("recurrence", ctypes.c_uint32),
        ("cycle_progress", ctypes.c_float),
        ("window_features", (ctypes.c_float * TIER2_FEATURE_DIM) * TIER2_WINDOW_STEPS),
        # Realized last-round outcome + per-proposal margins (Owner C lever).
        # Zeros = engine could not supply them; margin_proposals_n==0 means the
        # margin vector is absent, never a low-confidence signal.
        ("offered_last", ctypes.c_uint32),
        ("matched_last", ctypes.c_uint32),
        ("zero_match_run", ctypes.c_uint32),
        ("margin_proposals_n", ctypes.c_uint32),
        ("margin_last", ctypes.c_float * 8),
        ("_pad2", ctypes.c_uint8 * 336),
    ]


class Tier2AdvisorySlot(ctypes.Structure):
    _fields_ = [
        ("advisory_seq", ctypes.c_uint64),
        ("issued_step", ctypes.c_uint64),
        ("valid_until_step", ctypes.c_uint64),
        ("issued_timestamp_ns", ctypes.c_uint64),
        ("ane_exec_us", ctypes.c_float),
        ("proactive_spiral_prob", ctypes.c_float),
        ("spiral_prob_h8", ctypes.c_float),
        ("spiral_prob_h16", ctypes.c_float),
        ("preemptive_action", ctypes.c_uint32),
        ("recommended_moe_k", ctypes.c_uint32),
        ("eq4_rescale_enabled", ctypes.c_uint8),
        ("_pad_eq4", ctypes.c_uint8 * 3),
        ("eq4_alpha_hint", ctypes.c_float),
        ("moe_difficulty_score", ctypes.c_float),
        ("recommended_phase_route", ctypes.c_uint32),
        ("route_confidence", ctypes.c_float),
        ("backend_kind", ctypes.c_uint32),
        ("worker_alive_epoch", ctypes.c_uint64),
        ("_pad3", ctypes.c_uint8 * 936),
    ]


class Tier2ShmStats(ctypes.Structure):
    _fields_ = [
        ("tier2_heartbeat_ns", ctypes.c_uint64),
        ("tier2_inferences_total", ctypes.c_uint64),
        ("tier2_ane_jobs_total", ctypes.c_uint64),
        ("tier1_polls_total", ctypes.c_uint64),
        ("tier1_advisories_applied", ctypes.c_uint64),
        ("tier1_stale_fallbacks", ctypes.c_uint64),
        ("tier1_torn_fallbacks", ctypes.c_uint64),
        ("_pad4", ctypes.c_uint8 * 1992),
    ]


class Tier2ShmRegion(ctypes.Structure):
    _fields_ = [
        ("header", Tier2ShmHeader),
        ("telemetry", Tier2TelemetrySlot),
        ("advisory", Tier2AdvisorySlot),
        ("stats", Tier2ShmStats),
    ]


assert ctypes.sizeof(Tier2ShmHeader) == 64
assert ctypes.sizeof(Tier2TelemetrySlot) == 960
assert ctypes.sizeof(Tier2AdvisorySlot) == 1024
assert ctypes.sizeof(Tier2ShmStats) == 2048
assert ctypes.sizeof(Tier2ShmRegion) == TIER2_SHM_BYTES
assert Tier2ShmRegion.telemetry.offset == 64
assert Tier2ShmRegion.advisory.offset == 1024
assert Tier2ShmRegion.stats.offset == 2048


@dataclass(frozen=True)
class Tier2TelemetrySnapshot:
    telem_seq: int
    latest_step: int
    latest_timestamp_ns: int
    draft_k_cur: int
    moe_k_train: int
    vram_pressure: float
    kv_occupancy: float
    prompt_tokens: int
    hardware_flags: int
    valid_steps: int
    misses: int
    recurrence: int
    window_features: np.ndarray  # shape (16, 8), dtype float32
    cycle_progress: float = 0.0
    offered_last: int = 0
    matched_last: int = 0
    zero_match_run: int = 0
    margin_proposals_n: int = 0
    margin_last: tuple = ()  # per-proposal margins, up to 8; () = engine did not supply


@dataclass(frozen=True)
class Tier2Advisory:
    issued_step: int
    valid_until_step: int
    issued_timestamp_ns: int
    ane_exec_us: float
    proactive_spiral_prob: float
    spiral_prob_h8: float
    spiral_prob_h16: float
    preemptive_action: int
    recommended_moe_k: int
    eq4_rescale_enabled: bool
    eq4_alpha_hint: float
    moe_difficulty_score: float
    recommended_phase_route: int
    route_confidence: float
    backend_kind: int
    worker_alive_epoch: int


def compute_eq4_rescale(
    probs: np.ndarray, r_active: int, k_train: int
) -> tuple[np.ndarray, float]:
    """EMNLP 2026 Eq. 4 per-token MoE expert rescaling.

    alpha = sum(top_r(p)) / sum(top_k_train(p))
    w_routed = renorm(top_r(p)) * alpha
    """
    p = np.asarray(probs, dtype=np.float32)
    out = np.zeros_like(p)
    if p.size == 0 or r_active <= 0 or k_train <= 0:
        return out, 1.0
    r = min(int(r_active), p.size)
    k = min(int(k_train), p.size)
    order = np.argsort(-p, kind="stable")
    top_r = order[:r]
    top_k = order[:k]
    sum_r = float(np.sum(p[top_r]))
    sum_k = float(np.sum(p[top_k]))
    eps = 1e-8
    alpha = sum_r / max(sum_k, eps)
    if sum_r > eps:
        out[top_r] = p[top_r] / max(sum_k, eps)
    return out, float(alpha)


@cache
def _seqlock() -> ctypes.CDLL:
    """Compile once per process, never fall back to unordered loads."""
    with tempfile.TemporaryDirectory(prefix="tier2-") as tmp:
        so = Path(tmp) / "seqlock.so"
        subprocess.run(["cc", "-O2", "-std=c11", "-shared", "-fPIC",
                        str(Path(__file__).with_name("seqlock.c")), "-o", str(so)], check=True)
        lib = ctypes.CDLL(str(so))
    for fn in (lib.t2_write_begin, lib.t2_read_begin, lib.t2_read_end):
        fn.argtypes = [ctypes.c_void_p]
        fn.restype = ctypes.c_uint64
    lib.t2_write_end.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.t2_write_end.restype = None
    return lib


class Tier2ShmClient:
    """Memory-mapped lock-free SHM interface matching tier2_shm.h."""

    def __init__(self, path: str | Path, fd: int, mm: mmap.mmap, is_owner: bool) -> None:
        self.path = Path(path)
        self._fd = fd
        self._mm = mm
        self._is_owner = is_owner
        self._seq = _seqlock()
        self._reg = Tier2ShmRegion.from_buffer(mm)

    @classmethod
    def create(cls, path: str | Path, default_ttl_steps: int = 16) -> Tier2ShmClient:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(p, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            os.fchmod(fd, 0o600)
            os.ftruncate(fd, TIER2_SHM_BYTES)
            mm = mmap.mmap(fd, TIER2_SHM_BYTES, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            mm.seek(0)
            mm.write(b"\x00" * TIER2_SHM_BYTES)
            client = cls(p, fd, mm, is_owner=True)
            client._reg.header.magic = TIER2_SHM_MAGIC
            client._reg.header.abi_version = TIER2_SHM_ABI_VERSION
            client._reg.header.window_steps = TIER2_WINDOW_STEPS
            client._reg.header.feature_dim = TIER2_FEATURE_DIM
            client._reg.header.flags = 0
            client._reg.header.default_ttl_steps = max(1, int(default_ttl_steps))
            return client
        except BaseException:
            os.close(fd)
            raise

    @classmethod
    def open(cls, path: str | Path, timeout_s: float = 0.0) -> Tier2ShmClient:
        p = Path(path)
        deadline = time.monotonic() + max(0.0, timeout_s)
        while True:
            if p.exists() and p.stat().st_size >= TIER2_SHM_BYTES:
                break
            if time.monotonic() >= deadline:
                raise FileNotFoundError(f"Tier2 SHM region missing or undersized: {p}")
            time.sleep(0.005)
        fd = os.open(p, os.O_RDWR)
        try:
            mm = mmap.mmap(fd, TIER2_SHM_BYTES, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            client = cls(p, fd, mm, is_owner=False)
            if (
                client._reg.header.magic != TIER2_SHM_MAGIC
                or client._reg.header.abi_version != TIER2_SHM_ABI_VERSION
            ):
                client.close()
                raise ValueError("Invalid Tier2 SHM magic or ABI version")
            return client
        except BaseException:
            os.close(fd)
            raise

    def close(self) -> None:
        if hasattr(self, "_reg"):
            del self._reg
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fd", -1) >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> Tier2ShmClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @property
    def default_ttl_steps(self) -> int:
        v = int(self._reg.header.default_ttl_steps)
        return v if v > 0 else 16

    def set_worker_status(self, online: bool, ane_hardware: bool) -> None:
        flags = 0
        if online:
            flags |= TIER2_HDR_FLAG_WORKER_ONLINE
        if ane_hardware:
            flags |= TIER2_HDR_FLAG_ANE_HARDWARE
        self._reg.header.flags = flags

    def push_telemetry_window(
        self,
        window_features: np.ndarray,
        latest_step: int,
        *,
        draft_k_cur: int = 4,
        moe_k_train: int = 8,
        vram_pressure: float = 0.0,
        kv_occupancy: float = 0.0,
        prompt_tokens: int = 0,
        hardware_flags: int = 0,
        valid_steps: int = TIER2_WINDOW_STEPS,
        misses: int = 0,
        recurrence: int = 0,
        cycle_progress: float = 0.0,
        offered_last: int = 0,
        matched_last: int = 0,
        zero_match_run: int = 0,
        margin_last: tuple = (),
    ) -> None:
        arr = np.asarray(window_features, dtype=np.float32)
        if arr.shape != (TIER2_WINDOW_STEPS, TIER2_FEATURE_DIM):
            raise ValueError(f"Expected (16, 8) window_features, got {arr.shape}")
        t = self._reg.telemetry
        seq = ctypes.byref(t, Tier2TelemetrySlot.telem_seq.offset)
        odd = self._seq.t2_write_begin(seq)
        t.latest_step = int(latest_step)
        t.latest_timestamp_ns = time.monotonic_ns()
        t.draft_k_cur = int(draft_k_cur)
        t.moe_k_train = int(moe_k_train)
        t.vram_pressure = float(vram_pressure)
        t.kv_occupancy = float(kv_occupancy)
        t.prompt_tokens = int(prompt_tokens)
        t.hardware_flags = int(hardware_flags)
        t.valid_steps = int(valid_steps)
        t.misses = int(misses)
        t.recurrence = int(recurrence)
        t.cycle_progress = cycle_progress
        t.offered_last = int(offered_last)
        t.matched_last = int(matched_last)
        t.zero_match_run = int(zero_match_run)
        margins = tuple(margin_last)[:8]
        t.margin_proposals_n = len(margins)
        np.ctypeslib.as_array(t.margin_last)[:] = list(margins) + [0.0] * (8 - len(margins))
        np.ctypeslib.as_array(t.window_features)[:] = arr
        self._seq.t2_write_end(seq, odd)

    def read_telemetry_window(self) -> Tier2TelemetrySnapshot | None:
        t = self._reg.telemetry
        for _ in range(3):
            seq = ctypes.byref(t, Tier2TelemetrySlot.telem_seq.offset)
            s1 = self._seq.t2_read_begin(seq)
            if s1 == 0 or (s1 & 1) != 0:
                return None
            latest_step = int(t.latest_step)
            latest_ts = int(t.latest_timestamp_ns)
            draft_k_cur = int(t.draft_k_cur)
            moe_k_train = int(t.moe_k_train)
            vram_pressure = float(t.vram_pressure)
            kv_occupancy = float(t.kv_occupancy)
            prompt_tokens = int(t.prompt_tokens)
            hardware_flags = int(t.hardware_flags)
            valid_steps = int(t.valid_steps)
            misses = int(t.misses)
            recurrence = int(t.recurrence)
            progress = float(t.cycle_progress)
            offered_last = int(t.offered_last)
            matched_last = int(t.matched_last)
            zero_match_run = int(t.zero_match_run)
            margin_n = int(t.margin_proposals_n)
            margins = tuple(float(v) for v in np.ctypeslib.as_array(t.margin_last)[:margin_n])
            win = np.array(np.ctypeslib.as_array(t.window_features), dtype=np.float32, copy=True)
            s2 = self._seq.t2_read_end(seq)
            if s1 == s2:
                return Tier2TelemetrySnapshot(
                    telem_seq=s1,
                    latest_step=latest_step,
                    latest_timestamp_ns=latest_ts,
                    draft_k_cur=draft_k_cur,
                    moe_k_train=moe_k_train,
                    vram_pressure=vram_pressure,
                    kv_occupancy=kv_occupancy,
                    prompt_tokens=prompt_tokens,
                    hardware_flags=hardware_flags,
                    valid_steps=valid_steps,
                    misses=misses,
                    recurrence=recurrence,
                    cycle_progress=progress,
                    window_features=win,
                    offered_last=offered_last,
                    matched_last=matched_last,
                    zero_match_run=zero_match_run,
                    margin_proposals_n=margin_n,
                    margin_last=margins,
                )
        return None

    def publish_advisory(self, adv: Tier2Advisory, *, increment_ane_jobs: int = 0) -> None:
        a = self._reg.advisory
        seq = ctypes.byref(a, Tier2AdvisorySlot.advisory_seq.offset)
        odd = self._seq.t2_write_begin(seq)
        a.issued_step = int(adv.issued_step)
        a.valid_until_step = int(adv.valid_until_step)
        a.issued_timestamp_ns = int(adv.issued_timestamp_ns)
        a.ane_exec_us = float(adv.ane_exec_us)
        a.proactive_spiral_prob = float(adv.proactive_spiral_prob)
        a.spiral_prob_h8 = float(adv.spiral_prob_h8)
        a.spiral_prob_h16 = float(adv.spiral_prob_h16)
        a.preemptive_action = int(adv.preemptive_action)
        a.recommended_moe_k = int(adv.recommended_moe_k)
        a.eq4_rescale_enabled = 1 if adv.eq4_rescale_enabled else 0
        a.eq4_alpha_hint = float(adv.eq4_alpha_hint)
        a.moe_difficulty_score = float(adv.moe_difficulty_score)
        a.recommended_phase_route = int(adv.recommended_phase_route)
        a.route_confidence = float(adv.route_confidence)
        a.backend_kind = int(adv.backend_kind)
        a.worker_alive_epoch = int(adv.worker_alive_epoch)
        self._seq.t2_write_end(seq, odd)

        st = self._reg.stats
        st.tier2_heartbeat_ns = time.monotonic_ns()
        st.tier2_inferences_total += 1
        if increment_ane_jobs > 0:
            st.tier2_ane_jobs_total += int(increment_ane_jobs)

    def poll_advisory(self, current_step: int) -> Tier2Advisory | None:
        a = self._reg.advisory
        seq = ctypes.byref(a, Tier2AdvisorySlot.advisory_seq.offset)
        s1 = self._seq.t2_read_begin(seq)
        if s1 == 0 or (s1 & 1) != 0:
            return None
        adv = Tier2Advisory(
            issued_step=int(a.issued_step),
            valid_until_step=int(a.valid_until_step),
            issued_timestamp_ns=int(a.issued_timestamp_ns),
            ane_exec_us=float(a.ane_exec_us),
            proactive_spiral_prob=float(a.proactive_spiral_prob),
            spiral_prob_h8=float(a.spiral_prob_h8),
            spiral_prob_h16=float(a.spiral_prob_h16),
            preemptive_action=int(a.preemptive_action),
            recommended_moe_k=int(a.recommended_moe_k),
            eq4_rescale_enabled=bool(a.eq4_rescale_enabled),
            eq4_alpha_hint=float(a.eq4_alpha_hint),
            moe_difficulty_score=float(a.moe_difficulty_score),
            recommended_phase_route=int(a.recommended_phase_route),
            route_confidence=float(a.route_confidence),
            backend_kind=int(a.backend_kind),
            worker_alive_epoch=int(a.worker_alive_epoch),
        )
        s2 = self._seq.t2_read_end(seq)
        if s1 != s2 or current_step > adv.valid_until_step:
            return None
        return adv
