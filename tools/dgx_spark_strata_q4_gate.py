#!/usr/bin/env python3
"""G67: Matched c=1/2/4/8 Strata Q4 concurrency gate & JSON receipt verifier for DGX Spark.

One command runs the matched c=1/2/4/8 Strata Q4 concurrency sweep and writes a
verifiable JSON receipt containing:
  - tested commit SHA (git rev-parse HEAD)
  - eo.slots (matched per concurrency level: 1, 2, 4, 8)
  - aggregate tok/s and per-request tok/s
  - TTFT (mean, p50, p95, max, and per-request seconds)
  - GPU memory footprint (GiB)
  - token parity against solo c=1 reference (100% required)

Pass thresholds (fail-closed):
  - c=1 aggregate tok/s >= 60.0
  - c=8 aggregate tok/s >= 115.0
  - 100% token parity at every level in {1, 2, 4, 8}
  - all four concurrency levels {1, 2, 4, 8} present, matched (eo.slots == c),
    with finite positive TTFT, throughput, GPU GiB and non-empty commit SHA

Usage:
  # Run on DGX Spark (default: matched ls-worker-strata-q4 --slots-parity-test):
  python3 tools/dgx_spark_strata_q4_gate.py \\
      --worker layer-splice/native/ls-worker-strata-q4 \\
      --model /path/to/Qwen4-35B-A3B-Compact.strata \\
      --out dgx-spark-strata-q4-gate.json

  # Verify an existing JSON receipt:
  python3 tools/dgx_spark_strata_q4_gate.py --verify dgx-spark-strata-q4-gate.json

  # Run CI negative/positive controls (rejects single-slot 58.35 tok/s at c=8,
  # missing concurrency level, parity mismatch, invalid eo.slots/metrics;
  # accepts a valid fixture):
  python3 tools/dgx_spark_strata_q4_gate.py --self-test

Exit status:
  0  gate passed (or all controls passed under --self-test)
  1  gate failed threshold / parity / schema check (or a negative control was not rejected)
  2  usage or missing input error
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPTS = REPO_ROOT / "receipts/2026-12-17-gb10-strata-mtp-panel/strata-prompts.txt"
DEFAULT_CONCURRENCIES = (1, 2, 4, 8)

SCHEMA = "neuralsplice.dgx-spark-strata-q4-concurrency-gate/v1"
GOAL = "G67"
RECORDED_SINGLE_SLOT_C8_TPS = 58.35
DEFAULT_MIN_C1_AGG_TPS = 60.0
DEFAULT_MIN_C8_AGG_TPS = 115.0

_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_SYNTHETIC_WORKERS = frozenset({"test_strata_q4_worker"})
_SYNTHETIC_MODELS = frozenset({"fake-multislot-q4", "synthetic-fake-multislot-q4"})
_RATE_REL_TOL = 0.005
_RATE_ABS_TOL = 0.05


def _rates_consistent(reported: float, derived: float) -> bool:
    return abs(reported - derived) <= max(_RATE_ABS_TOL, _RATE_REL_TOL * abs(derived))


class GateInputError(ValueError):
    """Malformed or incomplete receipt/invocation (fail-closed)."""


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        raise GateInputError("cannot compute percentile of empty sequence")
    ordered = sorted(float(v) for v in values)
    idx = min(len(ordered) - 1, max(0, round(pct * (len(ordered) - 1))))
    return ordered[idx]


def _git_commit(cwd: Path = REPO_ROOT) -> str:
    env_sha = (os.environ.get("GITHUB_SHA") or "").strip()
    try:
        done = subprocess.run(
            ["git", "-C", str(cwd), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if done.returncode == 0 and done.stdout.strip():
            return done.stdout.strip()
    except OSError:
        pass
    if env_sha:
        return env_sha
    return "unknown"


def _query_gpu_name(gpu: int) -> str | None:
    """Query nvidia-smi for the selected GPU's product name, or None if unavailable."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        done = subprocess.run(
            [
                smi,
                "-i",
                str(gpu),
                "--query-gpu=name",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    for line in done.stdout.splitlines():
        text = line.strip()
        if text:
            return text
    return None


def _is_dgx_spark_gpu_name(name: str | None) -> bool:
    if not _is_nonempty_str(name):
        return False
    return bool(re.search(r"\b(?:gb10|dgx\s+spark)\b", str(name).lower()))


def _detect_hardware_host(gpu: int) -> dict[str, Any]:
    """Inspect real host OS, ISA, and NVIDIA GPU identity rather than asserting dgx-spark."""
    system = platform.system()
    machine = platform.machine()
    gpu_name = _query_gpu_name(gpu)
    is_spark = system == "Linux" and machine in ("aarch64", "arm64") and _is_dgx_spark_gpu_name(gpu_name)
    target = "dgx-spark" if is_spark else f"{system.lower()}-{machine.lower()}"
    return {
        "system": system,
        "machine": machine,
        "gpu": gpu_name,
        "target": target,
    }


def _query_gpu_memory_mib(gpu: int) -> float | None:
    """Query nvidia-smi for current GPU memory usage in MiB, or None if unavailable."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        done = subprocess.run(
            [
                smi,
                "-i",
                str(gpu),
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    for line in done.stdout.splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            mib = float(text)
        except ValueError:
            continue
        if math.isfinite(mib) and mib >= 0.0:
            return mib
    return None


class GpuMemorySampler:
    """Poll nvidia-smi during a worker invocation to capture peak GPU GiB."""

    def __init__(self, gpu: int, interval_s: float = 0.2) -> None:
        self.gpu = gpu
        self.interval_s = interval_s
        self.baseline_mib: float | None = None
        self.peak_mib: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.baseline_mib = _query_gpu_memory_mib(self.gpu)
        if self.baseline_mib is not None:
            self.peak_mib = self.baseline_mib
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()

    def _poll(self) -> None:
        while not self._stop.is_set():
            mib = _query_gpu_memory_mib(self.gpu)
            if mib is not None:
                self.peak_mib = mib if self.peak_mib is None else max(self.peak_mib, mib)
            self._stop.wait(self.interval_s)

    def stop(self) -> float | None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        final_mib = _query_gpu_memory_mib(self.gpu)
        if final_mib is not None:
            self.peak_mib = final_mib if self.peak_mib is None else max(self.peak_mib, final_mib)
        if self.peak_mib is None or self.baseline_mib is None:
            return None
        # Only a positive delta above the pre-launch baseline is attributable to this run.
        if self.peak_mib <= self.baseline_mib:
            return None
        return round((self.peak_mib - self.baseline_mib) / 1024.0, 3)


def _parse_worker_group(
    raw: Mapping[str, Any],
    expected_c: int,
    *,
    worker_failed: bool = False,
    require_hardware_metrics: bool = False,
) -> dict[str, Any]:
    """Convert one worker parity/selftest group record into the canonical receipt level schema."""
    c = raw.get("concurrency", raw.get("slots"))
    if isinstance(c, bool) or not isinstance(c, int) or c != expected_c:
        raise GateInputError(f"worker group concurrency {c!r} != expected {expected_c}")

    for slot_field in ("slots", "active_slots"):
        if slot_field in raw:
            sv = raw.get(slot_field)
            if isinstance(sv, bool) or not isinstance(sv, int) or sv != expected_c:
                raise GateInputError(f"c={expected_c}: worker group {slot_field} {sv!r} != expected {expected_c}")

    if "eo_slots" in raw and "eo.slots" in raw and raw["eo_slots"] != raw["eo.slots"]:
        raise GateInputError(
            f"c={expected_c}: contradictory eo.slots ({raw['eo.slots']!r}) vs eo_slots ({raw['eo_slots']!r})"
        )
    eo_slots = raw.get("eo_slots", raw.get("eo.slots"))
    if isinstance(eo_slots, bool) or not isinstance(eo_slots, int) or eo_slots < 1:
        raise GateInputError(f"c={expected_c}: invalid eo.slots {eo_slots!r}")

    identical = raw.get("identical")
    total = raw.get("total")
    if isinstance(identical, bool) or not isinstance(identical, int) or identical < 0:
        raise GateInputError(f"c={expected_c}: invalid identical count {identical!r}")
    if isinstance(total, bool) or not isinstance(total, int) or total < expected_c:
        raise GateInputError(f"c={expected_c}: invalid total count {total!r}")

    decode_s = raw.get("decode_s")
    prefill_s = raw.get("prefill_s")
    if not _is_finite_number(decode_s) or float(decode_s) <= 0.0:
        raise GateInputError(f"c={expected_c}: decode_s must be finite and > 0, got {decode_s!r}")
    if not _is_finite_number(prefill_s) or float(prefill_s) < 0.0:
        raise GateInputError(f"c={expected_c}: prefill_s must be finite and >= 0, got {prefill_s!r}")
    decode_sf = float(decode_s)
    prefill_sf = float(prefill_s)
    tokens_per_req_raw = raw.get("tokens_per_request", 0)
    if (
        isinstance(tokens_per_req_raw, bool)
        or not isinstance(tokens_per_req_raw, int)
        or tokens_per_req_raw < 2
    ):
        raise GateInputError(
            f"c={expected_c}: tokens_per_request must be integer >= 2, got {tokens_per_req_raw!r}"
        )
    tokens_per_req = int(tokens_per_req_raw)

    # Derive canonical decode rates directly from raw measurements (gen - 1) / decode_s
    # and conservatively take the minimum of derived and reported rates so neither
    # rounding up nor a slightly lower reported rate can cross a mandatory floor.
    decoded_tokens = tokens_per_req - 1
    derived_per_req = float(decoded_tokens) / decode_sf
    derived_agg = float(expected_c) * derived_per_req

    agg_candidates = [raw[k] for k in ("aggregate_tok_s", "agg_wall_tps") if k in raw and raw[k] is not None]
    aggregate_tok_s = derived_agg
    if agg_candidates:
        agg_vals: list[float] = []
        for agg_raw in agg_candidates:
            if not _is_finite_number(agg_raw) or float(agg_raw) <= 0.0:
                raise GateInputError(f"c={expected_c}: invalid aggregate_tok_s {agg_raw!r}")
            agg_raw_f = float(agg_raw)
            if not _rates_consistent(agg_raw_f, derived_agg):
                raise GateInputError(
                    f"c={expected_c}: reported aggregate_tok_s {agg_raw_f:.6f} disagrees with "
                    f"derived {derived_agg:.6f} ({expected_c}*{decoded_tokens}/{decode_sf:.9f})"
                )
            agg_vals.append(agg_raw_f)
        if len(agg_vals) > 1 and max(agg_vals) != min(agg_vals):
            raise GateInputError(
                f"c={expected_c}: contradictory aggregate_tok_s ({raw.get('aggregate_tok_s')!r}) "
                f"vs agg_wall_tps ({raw.get('agg_wall_tps')!r})"
            )
        aggregate_tok_s = min(derived_agg, *agg_vals)

    per_req_candidates = [raw[k] for k in ("per_request_tok_s", "c1_wall_tps") if k in raw and raw[k] is not None]
    per_request_tok_s = derived_per_req
    if per_req_candidates:
        per_req_vals: list[float] = []
        for per_req_raw in per_req_candidates:
            if not _is_finite_number(per_req_raw) or float(per_req_raw) <= 0.0:
                raise GateInputError(f"c={expected_c}: invalid per_request_tok_s {per_req_raw!r}")
            per_req_raw_f = float(per_req_raw)
            if not _rates_consistent(per_req_raw_f, derived_per_req):
                raise GateInputError(
                    f"c={expected_c}: reported per_request_tok_s {per_req_raw_f:.6f} disagrees with "
                    f"derived {derived_per_req:.6f} ({decoded_tokens}/{decode_sf:.9f})"
                )
            per_req_vals.append(per_req_raw_f)
        if len(per_req_vals) > 1 and max(per_req_vals) != min(per_req_vals):
            raise GateInputError(
                f"c={expected_c}: contradictory per_request_tok_s ({raw.get('per_request_tok_s')!r}) "
                f"vs c1_wall_tps ({raw.get('c1_wall_tps')!r})"
            )
        per_request_tok_s = min(derived_per_req, *per_req_vals)

    # TTFT: hardware receipts require genuine per-request ttft_s measurements;
    # synthetic offline tests may accept legacy prefill_s fallback.
    ttft_obj = raw.get("ttft_s")
    if isinstance(ttft_obj, Mapping):
        per_req_raw_ttft = ttft_obj.get("per_request")
        if isinstance(per_req_raw_ttft, list) and len(per_req_raw_ttft) == expected_c:
            raw_vals = [float(v) for v in per_req_raw_ttft if _is_finite_number(v)]
            if len(raw_vals) != expected_c or any(v < 0.0 for v in raw_vals):
                raise GateInputError(f"c={expected_c}: negative or invalid ttft_s.per_request")
            if require_hardware_metrics and any(v <= 0.0 for v in raw_vals):
                raise GateInputError(f"c={expected_c}: hardware ttft_s.per_request must be strictly > 0")
            # Sub-microsecond stub clocks can report exact 0.0; floor to 1 ns
            # while still rejecting negative, NaN, Inf, or non-numeric values.
            per_req_s = [v if v > 0.0 else 1e-9 for v in raw_vals]
        else:
            raise GateInputError(f"c={expected_c}: ttft_s.per_request must have {expected_c} finite entries")
        mean_s = float(ttft_obj["mean"]) if _is_finite_number(ttft_obj.get("mean")) and float(ttft_obj["mean"]) > 0.0 else sum(per_req_s) / len(per_req_s)
        p50_s = float(ttft_obj["p50"]) if _is_finite_number(ttft_obj.get("p50")) and float(ttft_obj["p50"]) > 0.0 else _percentile(per_req_s, 0.50)
        p95_s = float(ttft_obj["p95"]) if _is_finite_number(ttft_obj.get("p95")) and float(ttft_obj["p95"]) > 0.0 else _percentile(per_req_s, 0.95)
        max_s = float(ttft_obj["max"]) if _is_finite_number(ttft_obj.get("max")) and float(ttft_obj["max"]) > 0.0 else max(per_req_s)
    elif require_hardware_metrics:
        raise GateInputError(f"c={expected_c}: hardware receipt requires explicit per-request ttft_s measurements")
    elif _is_finite_number(raw.get("ttft_ms")) and float(raw["ttft_ms"]) >= 0.0:
        mean_s = float(raw["ttft_ms"]) / 1000.0
        p50_s = mean_s
        p95_s = mean_s
        max_s = mean_s
        per_req_s = [round(mean_s, 6)] * expected_c
    else:
        # Fallback for legacy synthetic workers that report prefill_s without per-request ttft_s.
        mean_s = prefill_sf / float(expected_c) if expected_c > 1 else prefill_sf
        if mean_s <= 0.0:
            raise GateInputError(f"c={expected_c}: could not derive positive TTFT")
        p50_s = mean_s
        p95_s = prefill_sf
        max_s = prefill_sf
        per_req_s = [round(mean_s, 6)] * expected_c

    # Preserve 6 decimal places in ms so sub-microsecond offline timings stay strictly > 0.
    ttft_ms_block = {
        "mean": round(max(mean_s * 1000.0, 1e-6), 6),
        "p50": round(max(p50_s * 1000.0, 1e-6), 6),
        "p95": round(max(p95_s * 1000.0, 1e-6), 6),
        "max": round(max(max_s * 1000.0, 1e-6), 6),
        "per_request": [round(max(v * 1000.0, 1e-6), 6) for v in per_req_s],
    }

    gpu_gib = raw.get("gpu_gib")
    gpu_mem_source = raw.get("gpu_mem_source")
    if gpu_gib is not None:
        if not _is_finite_number(gpu_gib) or float(gpu_gib) <= 0.0:
            raise GateInputError(f"c={expected_c}: invalid gpu_gib {gpu_gib!r}")
        gpu_gib_val: float | None = round(float(gpu_gib), 3)
    else:
        gpu_gib_val = None
    if require_hardware_metrics and (
        gpu_gib_val is None or gpu_mem_source in (None, "", "unavailable")
    ):
        raise GateInputError(
            f"c={expected_c}: hardware receipt requires attributable GPU memory measurement "
            f"(got gpu_gib={gpu_gib_val!r}, gpu_mem_source={gpu_mem_source!r})"
        )

    first_diff_prompt = raw.get("first_diff_prompt", -1)
    first_diff_obj = (
        {
            "prompt": first_diff_prompt,
            "token_index": raw.get("first_diff_tok"),
            "solo_token": raw.get("first_diff_solo"),
            "batch_token": raw.get("first_diff_batch"),
        }
        if first_diff_prompt is not None
        and not isinstance(first_diff_prompt, bool)
        and int(first_diff_prompt) >= 0
        else None
    )
    parity_pass = (
        not worker_failed
        and first_diff_obj is None
        and identical == total
        and total == expected_c
    )

    return {
        "concurrency": expected_c,
        "eo.slots": eo_slots,
        "requests": total,
        "tokens_per_request": tokens_per_req,
        "aggregate_tok_s": float(aggregate_tok_s),
        "per_request_tok_s": float(per_request_tok_s),
        "aggregate_gpu_tok_s": float(raw["agg_gpu_tps"]) if _is_finite_number(raw.get("agg_gpu_tps")) else None,
        "per_request_gpu_tok_s": float(raw["c1_gpu_tps"]) if _is_finite_number(raw.get("c1_gpu_tps")) else None,
        "ttft_ms": ttft_ms_block,
        "gpu_gib": gpu_gib_val,
        "gpu_mem_source": raw.get("gpu_mem_source"),
        "state_mib": round(float(raw["state_mib"]), 3) if _is_finite_number(raw.get("state_mib")) else None,
        "prefill_s": round(prefill_sf, 9),
        "decode_s": round(decode_sf, 9),
        "parity": {
            "identical": identical,
            "total": total,
            "ratio": round(identical / total, 6) if total > 0 else 0.0,
            "pass": parity_pass,
            "first_diff": first_diff_obj,
        },
    }


def _combine_matched_levels(
    level_rows: Sequence[Mapping[str, Any]],
    *,
    commit: str,
    model: str,
    worker: str,
    kv_format: str,
    prompts_file: str,
    gen_tokens: int,
    mode: str,
    measurement_kind: str = "hardware",
    host: Mapping[str, Any] | None = None,
    min_c1_agg_tps: float = DEFAULT_MIN_C1_AGG_TPS,
    min_c8_agg_tps: float = DEFAULT_MIN_C8_AGG_TPS,
    notes: Sequence[str] = (),
) -> dict[str, Any]:
    levels: dict[str, dict[str, Any]] = {}
    for row in level_rows:
        c = int(row["concurrency"])
        if str(c) in levels:
            raise GateInputError(f"duplicate concurrency level c={c}")
        levels[str(c)] = dict(row)

    host_block = (
        dict(host)
        if host is not None
        else {
            "system": platform.system(),
            "machine": platform.machine(),
            "gpu": None,
            "target": "synthetic-cpu" if measurement_kind == "synthetic" else f"{platform.system().lower()}-{platform.machine().lower()}",
        }
    )

    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "goal": GOAL,
        "measurement_kind": measurement_kind,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": commit,
        "host": host_block,
        "engine": "strata-q4",
        "model": model,
        "worker": worker,
        "mode": mode,
        "kv_format": kv_format,
        "prompts_file": prompts_file,
        "gen_tokens": gen_tokens,
        "concurrencies": sorted(int(k) for k in levels),
        "eo.slots": {str(c): levels[str(c)]["eo.slots"] for c in sorted(int(k) for k in levels)},
        "thresholds": {
            "c1_min_aggregate_tok_s": float(min_c1_agg_tps),
            "c8_min_aggregate_tok_s": float(min_c8_agg_tps),
            "require_parity_ratio": 1.0,
            "required_concurrencies": list(DEFAULT_CONCURRENCIES),
        },
        "levels": levels,
    }
    if notes:
        receipt["notes"] = list(notes)

    checks = evaluate_receipt(receipt, allow_synthetic=(measurement_kind == "synthetic"))
    receipt["checks"] = checks
    receipt["verdict"] = "pass" if checks["pass"] else "fail"
    return receipt


def evaluate_receipt(
    receipt: Mapping[str, Any],
    *,
    min_c1_agg_tps: float | None = None,
    min_c8_agg_tps: float | None = None,
    allow_synthetic: bool = False,
) -> dict[str, Any]:
    """Strictly evaluate a G67 Strata Q4 concurrency gate receipt (fail-closed)."""
    failures: list[str] = []

    if not isinstance(receipt, Mapping):
        return {
            "pass": False,
            "c1_aggregate_tok_s": None,
            "c1_min_aggregate_tok_s": DEFAULT_MIN_C1_AGG_TPS,
            "c8_aggregate_tok_s": None,
            "c8_min_aggregate_tok_s": DEFAULT_MIN_C8_AGG_TPS,
            "parity_ratio": 0.0,
            "missing_concurrencies": [str(c) for c in DEFAULT_CONCURRENCIES],
            "failures": ["receipt root must be a JSON object"],
        }

    if receipt.get("schema") != SCHEMA:
        failures.append(f"unexpected schema: {receipt.get('schema')!r} (expected {SCHEMA!r})")

    if receipt.get("engine") != "strata-q4":
        failures.append(f"unexpected engine: {receipt.get('engine')!r} (expected 'strata-q4')")

    mode = receipt.get("mode")
    if mode not in ("parity-test", "sweep"):
        failures.append(f"unexpected mode: {mode!r} (expected 'parity-test' or 'sweep')")

    measurement_kind = receipt.get("measurement_kind")
    if measurement_kind not in ("hardware", "synthetic"):
        failures.append(
            f"invalid or missing measurement_kind: {measurement_kind!r} (expected 'hardware' or 'synthetic')"
        )
    elif measurement_kind == "synthetic" and not allow_synthetic:
        failures.append(
            "synthetic receipt rejected (pass --allow-synthetic only for offline CI verification)"
        )

    model = receipt.get("model")
    if not _is_nonempty_str(model):
        failures.append(f"missing or empty model: {model!r}")

    worker = receipt.get("worker")
    if not _is_nonempty_str(worker):
        failures.append(f"missing or empty worker: {worker!r}")

    host = receipt.get("host")
    if not isinstance(host, Mapping):
        failures.append("missing or invalid host object")
        host = {}

    if measurement_kind == "hardware":
        if mode != "parity-test":
            failures.append(f"hardware receipt must use mode='parity-test', got {mode!r}")
        if host.get("system") != "Linux":
            failures.append(f"hardware receipt host.system must be 'Linux', got {host.get('system')!r}")
        if host.get("machine") not in ("aarch64", "arm64"):
            failures.append(
                f"hardware receipt host.machine must be 'aarch64' (DGX Spark), got {host.get('machine')!r}"
            )
        if not _is_dgx_spark_gpu_name(host.get("gpu")):
            failures.append(
                f"hardware receipt host.gpu must identify DGX Spark / GB10 GPU, got {host.get('gpu')!r}"
            )
        if host.get("target") != "dgx-spark":
            failures.append(f"hardware receipt host.target must be 'dgx-spark', got {host.get('target')!r}")
        if _is_nonempty_str(worker) and Path(str(worker)).name in _SYNTHETIC_WORKERS:
            failures.append(f"hardware receipt cannot use synthetic worker {worker!r}")
        if _is_nonempty_str(model) and str(model).strip() in _SYNTHETIC_MODELS:
            failures.append(f"hardware receipt cannot use synthetic model {model!r}")

    gen_tokens_raw = receipt.get("gen_tokens")
    gen_tokens: int | None = None
    if isinstance(gen_tokens_raw, bool) or not isinstance(gen_tokens_raw, int) or gen_tokens_raw < 2:
        failures.append(f"invalid or missing gen_tokens: {gen_tokens_raw!r} (expected integer >= 2)")
    else:
        gen_tokens = int(gen_tokens_raw)

    commit = receipt.get("commit")
    if not _is_nonempty_str(commit) or commit.strip().lower() == "unknown" or any(ch not in _HEX_CHARS for ch in commit.strip()) or len(commit.strip()) < 7:
        failures.append(f"invalid or missing tested commit: {commit!r}")

    thresholds_raw = receipt.get("thresholds")
    thresholds = thresholds_raw if isinstance(thresholds_raw, Mapping) else {}
    raw_c1_floor = (
        min_c1_agg_tps
        if min_c1_agg_tps is not None
        else thresholds.get("c1_min_aggregate_tok_s", DEFAULT_MIN_C1_AGG_TPS)
    )
    raw_c8_floor = (
        min_c8_agg_tps
        if min_c8_agg_tps is not None
        else thresholds.get("c8_min_aggregate_tok_s", DEFAULT_MIN_C8_AGG_TPS)
    )
    if not _is_finite_number(raw_c1_floor):
        failures.append(f"invalid c1 threshold: {raw_c1_floor!r}")
        eff_c1_floor = DEFAULT_MIN_C1_AGG_TPS
    else:
        c1_floor = float(raw_c1_floor)
        if c1_floor < DEFAULT_MIN_C1_AGG_TPS:
            failures.append(f"c1 threshold {c1_floor} is below mandatory floor {DEFAULT_MIN_C1_AGG_TPS}")
        eff_c1_floor = max(DEFAULT_MIN_C1_AGG_TPS, c1_floor)

    if not _is_finite_number(raw_c8_floor):
        failures.append(f"invalid c8 threshold: {raw_c8_floor!r}")
        eff_c8_floor = DEFAULT_MIN_C8_AGG_TPS
    else:
        c8_floor = float(raw_c8_floor)
        if c8_floor < DEFAULT_MIN_C8_AGG_TPS:
            failures.append(f"c8 threshold {c8_floor} is below mandatory floor {DEFAULT_MIN_C8_AGG_TPS}")
        eff_c8_floor = max(DEFAULT_MIN_C8_AGG_TPS, c8_floor)

    if "require_parity_ratio" in thresholds:
        req_parity = thresholds.get("require_parity_ratio")
        if not _is_finite_number(req_parity) or float(req_parity) < 1.0:
            failures.append(f"require_parity_ratio {req_parity!r} is below mandatory 1.0")

    top_eo_slots = receipt.get("eo.slots")
    if top_eo_slots is not None and not isinstance(top_eo_slots, Mapping):
        failures.append(f"top-level eo.slots must be a JSON object, got {type(top_eo_slots).__name__}")
        top_eo_slots = None

    levels = receipt.get("levels")
    if not isinstance(levels, Mapping):
        failures.append("missing levels mapping")
        levels = {}

    required_keys = {str(c) for c in DEFAULT_CONCURRENCIES}
    present_keys = set(levels.keys())
    missing = sorted(required_keys - present_keys, key=int)
    if missing:
        failures.append(f"missing concurrency level(s): {', '.join(missing)}")

    c1_agg: float | None = None
    c1_per_req: float | None = None
    c1_derived: float | None = None
    c8_agg: float | None = None
    c8_derived: float | None = None
    parity_ratios: list[float] = []

    level_concurrencies: list[int] = []
    for raw_key in levels:
        try:
            c_int = int(raw_key)
        except (TypeError, ValueError):
            failures.append(f"invalid concurrency level key: {raw_key!r}")
            continue
        if str(c_int) != str(raw_key) or c_int < 1 or c_int > 64:
            failures.append(f"invalid concurrency level key: {raw_key!r}")
            continue
        level_concurrencies.append(c_int)

    for c in sorted(set(level_concurrencies)):
        key = str(c)
        entry = levels[key]
        if not isinstance(entry, Mapping):
            failures.append(f"c={c}: level entry must be a JSON object")
            continue

        conc = entry.get("concurrency")
        if isinstance(conc, bool) or conc != c:
            failures.append(f"c={c}: concurrency field mismatch ({conc!r})")
        for slot_alias in ("slots", "active_slots"):
            if slot_alias in entry:
                sv = entry.get(slot_alias)
                if isinstance(sv, bool) or not isinstance(sv, int) or sv != c:
                    failures.append(f"c={c}: contradictory {slot_alias} ({sv!r}) != concurrency {c}")

        if "eo.slots" in entry and "eo_slots" in entry and entry["eo.slots"] != entry["eo_slots"]:
            failures.append(
                f"c={c}: contradictory eo.slots ({entry['eo.slots']!r}) vs eo_slots ({entry['eo_slots']!r})"
            )
        eo_slots = entry.get("eo.slots", entry.get("eo_slots"))
        if isinstance(eo_slots, bool) or not isinstance(eo_slots, int) or eo_slots != c:
            failures.append(f"c={c}: matched eo.slots required (expected {c}, got {eo_slots!r})")
        if isinstance(top_eo_slots, Mapping) and key in top_eo_slots:
            top_val = top_eo_slots.get(key)
            if isinstance(top_val, bool) or not isinstance(top_val, int) or top_val != c:
                failures.append(f"c={c}: top-level eo.slots mismatch (expected {c}, got {top_val!r})")

        reqs = entry.get("requests")
        if isinstance(reqs, bool) or not isinstance(reqs, int) or reqs != c:
            failures.append(f"c={c}: requests must equal concurrency {c}, got {reqs!r}")

        toks_per_req = entry.get("tokens_per_request")
        if isinstance(toks_per_req, bool) or not isinstance(toks_per_req, int) or toks_per_req < 2:
            failures.append(f"c={c}: tokens_per_request must be integer >= 2, got {toks_per_req!r}")
            toks_per_req = None
        elif gen_tokens is not None and toks_per_req != gen_tokens:
            failures.append(
                f"c={c}: tokens_per_request {toks_per_req} does not match receipt gen_tokens {gen_tokens}"
            )

        decode_s = entry.get("decode_s")
        derived_per_req: float | None = None
        derived_agg: float | None = None
        if not _is_finite_number(decode_s) or float(decode_s) <= 0.0:
            failures.append(f"c={c}: decode_s must be finite > 0, got {decode_s!r}")
        elif toks_per_req is not None:
            derived_per_req = float(toks_per_req - 1) / float(decode_s)
            derived_agg = float(c) * derived_per_req
            if c == 1:
                c1_derived = derived_agg
            elif c == 8:
                c8_derived = derived_agg

        agg = entry.get("aggregate_tok_s")
        per_req = entry.get("per_request_tok_s")
        if "agg_wall_tps" in entry and entry["agg_wall_tps"] is not None:
            alias_agg = entry["agg_wall_tps"]
            if not _is_finite_number(alias_agg) or (
                _is_finite_number(agg) and float(alias_agg) != float(agg)
            ):
                failures.append(
                    f"c={c}: contradictory agg_wall_tps ({alias_agg!r}) vs aggregate_tok_s ({agg!r})"
                )
        if "c1_wall_tps" in entry and entry["c1_wall_tps"] is not None:
            alias_pr = entry["c1_wall_tps"]
            if not _is_finite_number(alias_pr) or (
                _is_finite_number(per_req) and float(alias_pr) != float(per_req)
            ):
                failures.append(
                    f"c={c}: contradictory c1_wall_tps ({alias_pr!r}) vs per_request_tok_s ({per_req!r})"
                )
        if not _is_finite_number(agg) or float(agg) <= 0.0:
            failures.append(f"c={c}: aggregate_tok_s must be finite > 0, got {agg!r}")
        else:
            agg_f = float(agg)
            if derived_agg is not None and not _rates_consistent(agg_f, derived_agg):
                failures.append(
                    f"c={c}: aggregate_tok_s {agg_f:.6f} disagrees with derived {derived_agg:.6f} from decode_s={float(decode_s):.9f}"
                )
            if c == 1:
                c1_agg = agg_f
            elif c == 8:
                c8_agg = agg_f

        if not _is_finite_number(per_req) or float(per_req) <= 0.0:
            failures.append(f"c={c}: per_request_tok_s must be finite > 0, got {per_req!r}")
        else:
            per_req_f = float(per_req)
            if derived_per_req is not None and not _rates_consistent(per_req_f, derived_per_req):
                failures.append(
                    f"c={c}: per_request_tok_s {per_req_f:.6f} disagrees with derived {derived_per_req:.6f} from decode_s={float(decode_s):.9f}"
                )
            if c == 1:
                c1_per_req = per_req_f

        ttft = entry.get("ttft_ms")
        if not isinstance(ttft, Mapping):
            failures.append(f"c={c}: missing ttft_ms object")
        else:
            for stat_key in ("mean", "p50", "p95", "max"):
                val = ttft.get(stat_key)
                if not _is_finite_number(val) or float(val) <= 0.0:
                    failures.append(f"c={c}: ttft_ms.{stat_key} must be finite > 0, got {val!r}")
            per_req_ttft = ttft.get("per_request")
            if not isinstance(per_req_ttft, list) or len(per_req_ttft) != c:
                failures.append(f"c={c}: ttft_ms.per_request must contain {c} entries")
            elif any(not _is_finite_number(v) or float(v) <= 0.0 for v in per_req_ttft):
                failures.append(f"c={c}: ttft_ms.per_request contains non-positive or non-finite entries")

        gpu_gib = entry.get("gpu_gib")
        if not _is_finite_number(gpu_gib) or float(gpu_gib) <= 0.0:
            failures.append(f"c={c}: gpu_gib must be finite > 0, got {gpu_gib!r}")
        if measurement_kind == "hardware":
            mem_src = entry.get("gpu_mem_source")
            if mem_src not in ("cuda-delta", "nvidia-smi-delta", "model-resident-estimate"):
                failures.append(
                    f"c={c}: hardware receipt requires valid gpu_mem_source "
                    f"(cuda-delta|nvidia-smi-delta|model-resident-estimate), got {mem_src!r}"
                )

        parity = entry.get("parity")
        if not isinstance(parity, Mapping):
            failures.append(f"c={c}: missing parity object")
            parity_ratios.append(0.0)
        else:
            ident = parity.get("identical")
            total = parity.get("total")
            ratio = parity.get("ratio")
            first_diff = parity.get("first_diff")
            if isinstance(ident, bool) or not isinstance(ident, int) or ident < 0:
                failures.append(f"c={c}: invalid parity.identical {ident!r}")
            if isinstance(total, bool) or not isinstance(total, int) or total != c:
                failures.append(f"c={c}: parity.total must equal concurrency {c}, got {total!r}")
            if isinstance(reqs, int) and not isinstance(reqs, bool) and isinstance(total, int) and not isinstance(total, bool) and total != reqs:
                failures.append(f"c={c}: parity.total {total} does not cover all requests ({reqs})")
            computed_ratio = (
                float(ident) / float(total)
                if isinstance(ident, int) and isinstance(total, int) and total > 0
                and not isinstance(ident, bool) and not isinstance(total, bool)
                else 0.0
            )
            if not _is_finite_number(ratio) or abs(float(ratio) - computed_ratio) > 1e-6:
                failures.append(f"c={c}: parity.ratio {ratio!r} disagrees with identical/total ({computed_ratio:.6f})")
            if _is_finite_number(ratio) and float(ratio) < 1.0:
                failures.append(f"c={c}: parity.ratio {float(ratio):.6f} < 1.0")
            if first_diff is not None:
                failures.append(f"c={c}: token parity mismatch: explicit first_diff present ({first_diff!r})")
            parity_ratios.append(min(computed_ratio, float(ratio)) if _is_finite_number(ratio) else computed_ratio)
            if computed_ratio < 1.0 or parity.get("pass") is not True or ident != total:
                failures.append(
                    f"c={c}: token parity mismatch ({ident}/{total}, ratio={computed_ratio:.4f}, pass={parity.get('pass')!r})"
                )

    c1_effective = min(v for v in (c1_agg, c1_derived) if v is not None) if (c1_agg is not None or c1_derived is not None) else None
    c8_effective = min(v for v in (c8_agg, c8_derived) if v is not None) if (c8_agg is not None or c8_derived is not None) else None

    if c1_effective is not None and c1_effective < eff_c1_floor:
        failures.append(f"c=1 aggregate tok/s {c1_effective:.6f} < {eff_c1_floor:.2f}")
    if c1_per_req is not None and c1_per_req < eff_c1_floor:
        failures.append(f"c=1 per-request decode tok/s {c1_per_req:.6f} < {eff_c1_floor:.2f}")
    if c8_effective is not None and c8_effective < eff_c8_floor:
        failures.append(f"c=8 aggregate tok/s {c8_effective:.6f} < {eff_c8_floor:.2f}")

    return {
        "pass": len(failures) == 0,
        "c1_aggregate_tok_s": round(c1_effective, 6) if c1_effective is not None else None,
        "c1_min_aggregate_tok_s": eff_c1_floor,
        "c8_aggregate_tok_s": round(c8_effective, 6) if c8_effective is not None else None,
        "c8_min_aggregate_tok_s": eff_c8_floor,
        "parity_ratio": round(min(parity_ratios), 6) if parity_ratios else 0.0,
        "missing_concurrencies": missing,
        "failures": failures,
    }


def verify_receipt_file(
    path: Path,
    *,
    min_c1_agg_tps: float | None = None,
    min_c8_agg_tps: float | None = None,
    allow_synthetic: bool = False,
) -> tuple[bool, dict[str, Any]]:
    if not path.is_file():
        raise GateInputError(f"receipt file not found: {path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GateInputError(f"unreadable JSON receipt {path}: {exc}") from exc
    checks = evaluate_receipt(
        doc,
        min_c1_agg_tps=min_c1_agg_tps,
        min_c8_agg_tps=min_c8_agg_tps,
        allow_synthetic=allow_synthetic,
    )
    return bool(checks["pass"]), checks


def _run_worker_level_parity_test(
    *,
    worker: Path,
    model: str,
    ple: str,
    concurrency: int,
    prompts_file: Path,
    gen_tokens: int,
    kv_format: str,
    max_ctx: int | None,
    gpu: int,
    no_warmup: bool,
    timeout_s: float,
    out_dir: Path,
) -> dict[str, Any]:
    report_path = out_dir / f"worker-c{concurrency}.json"
    cmd = [
        str(worker),
        "--slots-parity-test",
        "--slots",
        str(concurrency),
        "--concurrency",
        str(concurrency),
        "--lockstep-ttft",
        "--model",
        model,
        "--prompts-file",
        str(prompts_file),
        "--gen",
        str(gen_tokens),
        "--kv",
        kv_format,
        "--device",
        str(gpu),
        "--report",
        str(report_path),
    ]
    if ple:
        cmd.extend(["--ple-gguf", ple])
    if max_ctx is not None:
        cmd.extend(["--max-ctx", str(max_ctx)])
    if no_warmup:
        cmd.append("--no-warmup")

    sampler = GpuMemorySampler(gpu)
    sampler.start()
    try:
        done = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    finally:
        smi_peak_gib = sampler.stop()

    (out_dir / f"worker-c{concurrency}.log").write_text(
        (done.stdout or "") + (done.stderr or ""), encoding="utf-8"
    )
    if done.returncode not in (0, 3):
        raise GateInputError(
            f"worker failed at c={concurrency} (rc={done.returncode}): {(done.stderr or done.stdout).strip()[-400:]}"
        )
    if not report_path.is_file():
        raise GateInputError(f"worker did not write report JSON at c={concurrency}: {report_path}")
    try:
        worker_doc = json.loads(report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise GateInputError(f"invalid worker JSON at c={concurrency}: {exc}") from exc

    groups = worker_doc.get("groups")
    if not isinstance(groups, list) or len(groups) != 1:
        raise GateInputError(
            f"worker report at c={concurrency} must contain exactly 1 group, got {len(groups) if isinstance(groups, list) else type(groups).__name__}"
        )
    raw_group = dict(groups[0])
    # Cross-check top-level worker report fields against group-level fields before normalization.
    for top_slot_key in ("eo_slots", "slots_max"):
        if top_slot_key in worker_doc:
            top_v = worker_doc.get(top_slot_key)
            if isinstance(top_v, bool) or not isinstance(top_v, int) or top_v != concurrency:
                raise GateInputError(
                    f"c={concurrency}: worker report {top_slot_key}={top_v!r} != expected {concurrency}"
                )
    if "total" in worker_doc:
        top_total = worker_doc.get("total")
        if isinstance(top_total, bool) or not isinstance(top_total, int) or top_total != raw_group.get("total") or top_total != concurrency:
            raise GateInputError(
                f"c={concurrency}: worker report total={top_total!r} disagrees with group total={raw_group.get('total')!r} (expected {concurrency})"
            )
    if "identical" in worker_doc:
        top_ident = worker_doc.get("identical")
        if isinstance(top_ident, bool) or not isinstance(top_ident, int) or top_ident != raw_group.get("identical"):
            raise GateInputError(
                f"c={concurrency}: worker report identical={top_ident!r} disagrees with group identical={raw_group.get('identical')!r}"
            )

    raw_group["tokens_per_request"] = int(worker_doc.get("gen", gen_tokens))
    if raw_group.get("gpu_gib") is None and smi_peak_gib is not None:
        raw_group["gpu_gib"] = smi_peak_gib
        raw_group["gpu_mem_source"] = "nvidia-smi-delta"
    worker_failed = (
        done.returncode != 0
        or worker_doc.get("pass") is not True
        or worker_doc.get("identical") != worker_doc.get("total")
    )
    return _parse_worker_group(
        raw_group,
        concurrency,
        worker_failed=worker_failed,
        require_hardware_metrics=True,
    )


def _run_worker_sweep_parity_test(
    *,
    worker: Path,
    concurrencies: Sequence[int],
    prompts_file: Path,
    gen_tokens: int,
    kv_format: str,
    timeout_s: float,
    out_dir: Path,
) -> list[dict[str, Any]]:
    report_path = out_dir / "worker-sweep.json"
    cmd = [
        str(worker),
        "--matched-concurrency-gate",
        "--concurrency",
        ",".join(str(c) for c in concurrencies),
        "--prompts-file",
        str(prompts_file),
        "--gen",
        str(gen_tokens),
        "--kv",
        kv_format,
        "--report",
        str(report_path),
    ]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    (out_dir / "worker-sweep.log").write_text(
        (done.stdout or "") + (done.stderr or ""), encoding="utf-8"
    )
    if done.returncode not in (0, 3):
        raise GateInputError(
            f"worker sweep failed (rc={done.returncode}): {(done.stderr or done.stdout).strip()[-400:]}"
        )
    worker_doc = json.loads(report_path.read_text(encoding="utf-8"))
    groups = worker_doc.get("groups")
    if not isinstance(groups, list):
        raise GateInputError("worker sweep report missing groups")
    expected_set = set(concurrencies)
    seen: set[int] = set()
    parsed: list[dict[str, Any]] = []
    any_group_failed = False
    for raw in groups:
        c = raw.get("concurrency", raw.get("slots"))
        if isinstance(c, bool) or not isinstance(c, int) or c not in expected_set:
            raise GateInputError(f"worker sweep returned unexpected concurrency {c!r}")
        if c in seen:
            raise GateInputError(f"worker sweep returned duplicate concurrency c={c}")
        seen.add(c)
        row = dict(raw)
        row["tokens_per_request"] = int(worker_doc.get("gen", gen_tokens))
        parsed_row = _parse_worker_group(row, c)
        if not parsed_row["parity"]["pass"]:
            any_group_failed = True
        parsed.append(parsed_row)
    top_failed = (
        done.returncode != 0
        or worker_doc.get("pass") is not True
        or worker_doc.get("identical") != worker_doc.get("total")
    )
    if top_failed and not any_group_failed:
        for row in parsed:
            row["parity"]["pass"] = False
    return parsed


def run_gate(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    concurrencies = _parse_concurrencies_arg(args.concurrencies)
    prompts_path = Path(args.prompts)
    if not prompts_path.is_file():
        raise GateInputError(f"prompts file not found: {prompts_path}")
    if args.gen < 2:
        raise GateInputError(f"--gen must be >= 2, got {args.gen}")

    worker_path = Path(args.worker)
    if not worker_path.is_file():
        raise GateInputError(f"worker binary not found: {worker_path}")
    if args.mode == "parity-test" and not args.model:
        if worker_path.name in _SYNTHETIC_WORKERS:
            args.mode = "sweep"
        else:
            raise GateInputError("--model is required in parity-test mode")

    if args.mode == "sweep":
        if args.model:
            raise GateInputError(
                "--mode sweep runs the synthetic offline worker and cannot be attributed to a real --model"
            )
        measurement_kind = "synthetic"
        host_info = {
            "system": platform.system(),
            "machine": platform.machine(),
            "gpu": None,
            "target": "synthetic-cpu",
        }
        model_label = "synthetic-fake-multislot-q4"
    else:
        if worker_path.name in _SYNTHETIC_WORKERS:
            raise GateInputError(
                f"synthetic worker {worker_path.name!r} cannot run in hardware parity-test mode"
            )
        model_path = Path(args.model)
        if not model_path.is_file():
            raise GateInputError(f"model file not found: {model_path}")
        measurement_kind = "hardware"
        host_info = _detect_hardware_host(args.gpu)
        model_label = str(model_path)

    commit = args.commit.strip() if args.commit else _git_commit()
    kv_format = args.kv

    with tempfile.TemporaryDirectory(prefix="g67-strata-q4-") as tmp:
        out_dir = Path(tmp)
        level_rows: list[dict[str, Any]] = []
        if args.mode == "parity-test":
            for c in concurrencies:
                row = _run_worker_level_parity_test(
                    worker=worker_path,
                    model=args.model,
                    ple=args.ple,
                    concurrency=c,
                    prompts_file=prompts_path,
                    gen_tokens=args.gen,
                    kv_format=kv_format,
                    max_ctx=args.max_ctx,
                    gpu=args.gpu,
                    no_warmup=args.no_warmup,
                    timeout_s=args.timeout,
                    out_dir=out_dir,
                )
                level_rows.append(row)
        else:
            level_rows = _run_worker_sweep_parity_test(
                worker=worker_path,
                concurrencies=concurrencies,
                prompts_file=prompts_path,
                gen_tokens=args.gen,
                kv_format=kv_format,
                timeout_s=args.timeout,
                out_dir=out_dir,
            )

    receipt = _combine_matched_levels(
        level_rows,
        commit=commit,
        model=model_label,
        worker=str(worker_path),
        kv_format=kv_format,
        prompts_file=str(prompts_path),
        gen_tokens=args.gen,
        mode=args.mode,
        measurement_kind=measurement_kind,
        host=host_info,
        min_c1_agg_tps=args.min_c1_tps,
        min_c8_agg_tps=args.min_c8_tps,
        notes=args.note,
    )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp_out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        tmp_out.replace(out_path)

    return (0 if receipt["verdict"] == "pass" else 1), receipt


def _parse_concurrencies_arg(raw: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise GateInputError("--concurrencies cannot be empty")
    levels: list[int] = []
    for part in parts:
        try:
            val = int(part)
        except ValueError as exc:
            raise GateInputError(f"invalid concurrency {part!r}") from exc
        if val < 1 or val > 64 or val in levels:
            raise GateInputError(f"invalid or duplicate concurrency {val}")
        levels.append(val)
    return tuple(levels)


def valid_fixture(*, commit: str = "0123456789abcdef0123456789abcdef01234567") -> dict[str, Any]:
    """Canonical passing DGX Spark Strata Q4 c=1/2/4/8 fixture for tests & CI controls."""
    # All rates satisfy the exact native decode convention: c * (gen_tokens - 1) / decode_s.
    gen_tokens = 128
    dec_toks = gen_tokens - 1
    levels = {
        "1": {
            "concurrency": 1,
            "eo.slots": 1,
            "requests": 1,
            "tokens_per_request": gen_tokens,
            "aggregate_tok_s": 64.5,
            "per_request_tok_s": 64.5,
            "aggregate_gpu_tok_s": 65.2,
            "per_request_gpu_tok_s": 65.2,
            "ttft_ms": {"mean": 142.0, "p50": 142.0, "p95": 142.0, "max": 142.0, "per_request": [142.0]},
            "gpu_gib": 21.45,
            "gpu_mem_source": "cuda-delta",
            "state_mib": 128.0,
            "prefill_s": 0.142,
            "decode_s": round(1 * dec_toks / 64.5, 9),
            "parity": {"identical": 1, "total": 1, "ratio": 1.0, "pass": True, "first_diff": None},
        },
        "2": {
            "concurrency": 2,
            "eo.slots": 2,
            "requests": 2,
            "tokens_per_request": gen_tokens,
            "aggregate_tok_s": 102.4,
            "per_request_tok_s": 51.2,
            "aggregate_gpu_tok_s": 104.1,
            "per_request_gpu_tok_s": 52.05,
            "ttft_ms": {"mean": 218.5, "p50": 218.5, "p95": 221.0, "max": 221.0, "per_request": [216.0, 221.0]},
            "gpu_gib": 22.18,
            "gpu_mem_source": "cuda-delta",
            "state_mib": 256.0,
            "prefill_s": 0.437,
            "decode_s": round(2 * dec_toks / 102.4, 9),
            "parity": {"identical": 2, "total": 2, "ratio": 1.0, "pass": True, "first_diff": None},
        },
        "4": {
            "concurrency": 4,
            "eo.slots": 4,
            "requests": 4,
            "tokens_per_request": gen_tokens,
            "aggregate_tok_s": 138.8,
            "per_request_tok_s": 34.7,
            "aggregate_gpu_tok_s": 141.2,
            "per_request_gpu_tok_s": 35.3,
            "ttft_ms": {"mean": 342.0, "p50": 341.0, "p95": 358.0, "max": 358.0, "per_request": [330.0, 339.0, 341.0, 358.0]},
            "gpu_gib": 23.62,
            "gpu_mem_source": "cuda-delta",
            "state_mib": 512.0,
            "prefill_s": 1.368,
            "decode_s": round(4 * dec_toks / 138.8, 9),
            "parity": {"identical": 4, "total": 4, "ratio": 1.0, "pass": True, "first_diff": None},
        },
        "8": {
            "concurrency": 8,
            "eo.slots": 8,
            "requests": 8,
            "tokens_per_request": gen_tokens,
            "aggregate_tok_s": 164.2,
            "per_request_tok_s": 20.525,
            "aggregate_gpu_tok_s": 168.4,
            "per_request_gpu_tok_s": 21.05,
            "ttft_ms": {"mean": 612.5, "p50": 610.0, "p95": 648.0, "max": 648.0, "per_request": [582.0, 598.0, 604.0, 608.0, 610.0, 615.0, 635.0, 648.0]},
            "gpu_gib": 26.84,
            "gpu_mem_source": "cuda-delta",
            "state_mib": 1024.0,
            "prefill_s": 4.9,
            "decode_s": round(8 * dec_toks / 164.2, 9),
            "parity": {"identical": 8, "total": 8, "ratio": 1.0, "pass": True, "first_diff": None},
        },
    }
    return {
        "schema": SCHEMA,
        "goal": GOAL,
        "measurement_kind": "hardware",
        "created_utc": "2027-01-02T00:00:00Z",
        "commit": commit,
        "host": {"system": "Linux", "machine": "aarch64", "gpu": "NVIDIA GB10", "target": "dgx-spark"},
        "engine": "strata-q4",
        "model": "Qwen4-35B-A3B-Compact.strata",
        "worker": "layer-splice/native/ls-worker-strata-q4",
        "mode": "parity-test",
        "kv_format": "fp16",
        "prompts_file": "receipts/2026-12-17-gb10-strata-mtp-panel/strata-prompts.txt",
        "gen_tokens": gen_tokens,
        "concurrencies": [1, 2, 4, 8],
        "eo.slots": {"1": 1, "2": 2, "4": 4, "8": 8},
        "thresholds": {
            "c1_min_aggregate_tok_s": DEFAULT_MIN_C1_AGG_TPS,
            "c8_min_aggregate_tok_s": DEFAULT_MIN_C8_AGG_TPS,
            "require_parity_ratio": 1.0,
            "required_concurrencies": list(DEFAULT_CONCURRENCIES),
        },
        "levels": levels,
        "checks": {
            "pass": True,
            "c1_aggregate_tok_s": 64.5,
            "c1_min_aggregate_tok_s": DEFAULT_MIN_C1_AGG_TPS,
            "c8_aggregate_tok_s": 164.2,
            "c8_min_aggregate_tok_s": DEFAULT_MIN_C8_AGG_TPS,
            "parity_ratio": 1.0,
            "missing_concurrencies": [],
            "failures": [],
        },
        "verdict": "pass",
    }


def recorded_single_slot_c8_fixture(*, commit: str = "0123456789abcdef0123456789abcdef01234567") -> dict[str, Any]:
    """Negative-control fixture for the recorded single-slot result (58.35 tok/s at c=8)."""
    doc = copy.deepcopy(valid_fixture(commit=commit))
    doc["levels"]["8"]["eo.slots"] = 1
    doc["eo.slots"]["8"] = 1
    doc["levels"]["8"]["aggregate_tok_s"] = RECORDED_SINGLE_SLOT_C8_TPS
    doc["levels"]["8"]["per_request_tok_s"] = round(RECORDED_SINGLE_SLOT_C8_TPS / 8.0, 6)
    doc["levels"]["8"]["decode_s"] = round((8 * 127) / RECORDED_SINGLE_SLOT_C8_TPS, 9)
    doc["verdict"] = "fail"
    return doc


def missing_concurrency_fixture(missing_c: int = 4, *, commit: str = "0123456789abcdef0123456789abcdef01234567") -> dict[str, Any]:
    """Negative-control fixture with one required concurrency level omitted."""
    doc = copy.deepcopy(valid_fixture(commit=commit))
    doc["levels"].pop(str(missing_c), None)
    doc["eo.slots"].pop(str(missing_c), None)
    doc["concurrencies"] = [c for c in doc["concurrencies"] if c != missing_c]
    doc["verdict"] = "fail"
    return doc


def parity_mismatch_fixture(fail_c: int = 8, *, commit: str = "0123456789abcdef0123456789abcdef01234567") -> dict[str, Any]:
    """Negative-control fixture with a token parity mismatch at one concurrency level."""
    doc = copy.deepcopy(valid_fixture(commit=commit))
    total = doc["levels"][str(fail_c)]["parity"]["total"]
    ident = max(0, total - 1)
    doc["levels"][str(fail_c)]["parity"] = {
        "identical": ident,
        "total": total,
        "ratio": round(ident / total, 6),
        "pass": False,
        "first_diff": {"prompt": 1, "token_index": 12, "solo_token": 41, "batch_token": 99},
    }
    doc["verdict"] = "fail"
    return doc


def c8_below_115_fixture(
    tps: float = 114.5, *, commit: str = "0123456789abcdef0123456789abcdef01234567"
) -> dict[str, Any]:
    """Negative-control fixture with matched eo.slots=8 but c=8 aggregate below 115 tok/s."""
    doc = copy.deepcopy(valid_fixture(commit=commit))
    doc["levels"]["8"]["aggregate_tok_s"] = tps
    doc["levels"]["8"]["per_request_tok_s"] = round(tps / 8.0, 6)
    doc["levels"]["8"]["decode_s"] = round((8 * 127) / tps, 9)
    doc["verdict"] = "fail"
    return doc


def c1_below_60_fixture(
    tps: float = 59.5, *, commit: str = "0123456789abcdef0123456789abcdef01234567"
) -> dict[str, Any]:
    """Negative-control fixture with matched eo.slots=1 but c=1 decode below 60 tok/s."""
    doc = copy.deepcopy(valid_fixture(commit=commit))
    doc["levels"]["1"]["aggregate_tok_s"] = tps
    doc["levels"]["1"]["per_request_tok_s"] = tps
    doc["levels"]["1"]["decode_s"] = round(127.0 / tps, 9)
    doc["verdict"] = "fail"
    return doc


def run_negative_controls(*, out=sys.stdout) -> tuple[bool, list[dict[str, Any]]]:
    """Run all required G67 CI negative & positive controls; fail if any control misbehaves."""
    def say(msg: str = "") -> None:
        print(msg, file=out)

    cases: list[tuple[str, bool, dict[str, Any], tuple[str, ...]]] = [
        (
            "recorded-single-slot-c8-58.35",
            False,
            recorded_single_slot_c8_fixture(),
            ("58.35", "115.00"),
        ),
        (
            "c8-below-115-matched-slots",
            False,
            c8_below_115_fixture(114.5),
            ("114.50", "115.00"),
        ),
        (
            "c1-decode-below-60",
            False,
            c1_below_60_fixture(59.5),
            ("59.50", "60.00"),
        ),
        (
            "missing-concurrency-c1",
            False,
            missing_concurrency_fixture(1),
            ("missing concurrency", "1"),
        ),
        (
            "missing-concurrency-c2",
            False,
            missing_concurrency_fixture(2),
            ("missing concurrency", "2"),
        ),
        (
            "missing-concurrency-c4",
            False,
            missing_concurrency_fixture(4),
            ("missing concurrency", "4"),
        ),
        (
            "missing-concurrency-c8",
            False,
            missing_concurrency_fixture(8),
            ("missing concurrency", "8"),
        ),
        (
            "parity-mismatch-c8",
            False,
            parity_mismatch_fixture(8),
            ("parity mismatch",),
        ),
        (
            "valid-fixture-c1-2-4-8",
            True,
            valid_fixture(),
            (),
        ),
    ]

    results: list[dict[str, Any]] = []
    all_ok = True
    say("G67 Strata Q4 concurrency gate controls:")
    for name, expect_pass, fixture, expected_reasons in cases:
        checks = evaluate_receipt(fixture)
        actual_pass = bool(checks["pass"])
        joined = "; ".join(checks["failures"]).lower()
        if expect_pass:
            ok = actual_pass and not checks["failures"]
            status = "PASS" if ok else "FAIL"
            say(f"  [{status}] {name}: expected=accept actual={'accept' if actual_pass else 'reject'}")
            if not ok:
                say(f"         unexpected failures: {checks['failures']}")
        else:
            reason_ok = all(sub.lower() in joined for sub in expected_reasons)
            ok = (not actual_pass) and reason_ok
            status = "PASS" if ok else "FAIL"
            say(f"  [{status}] {name}: expected=reject actual={'reject' if not actual_pass else 'accept'}")
            say(f"         reasons: {checks['failures']}")
            if not ok:
                say(f"         expected reason substrings: {expected_reasons!r}")
        if not ok:
            all_ok = False
        results.append(
            {
                "control": name,
                "expected": "accept" if expect_pass else "reject",
                "actual": "accept" if actual_pass else "reject",
                "ok": ok,
                "failures": checks["failures"],
            }
        )

    say(f"G67 controls: {'PASS' if all_ok else 'FAIL'} ({sum(1 for r in results if r['ok'])}/{len(results)})")
    return all_ok, results


def format_summary(receipt: Mapping[str, Any]) -> str:
    checks = receipt.get("checks") or {}
    lines = [
        f"### G67 DGX Spark Strata Q4 Concurrency Gate — **{str(receipt.get('verdict', 'fail')).upper()}**",
        "",
        f"- Commit: `{receipt.get('commit', 'unknown')}`",
        f"- Model: `{receipt.get('model', 'unknown')}` | KV: `{receipt.get('kv_format', 'unknown')}` | Mode: `{receipt.get('mode', 'unknown')}`",
        "",
        "| c | eo.slots | Agg tok/s | Per-req tok/s | TTFT p50 (ms) | TTFT p95 (ms) | GPU GiB | Parity |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    levels = receipt.get("levels") if isinstance(receipt.get("levels"), Mapping) else {}
    for c in DEFAULT_CONCURRENCIES:
        row = levels.get(str(c))
        if not isinstance(row, Mapping):
            lines.append(f"| {c} | — | — | — | — | — | — | MISSING |")
            continue
        ttft = row.get("ttft_ms") if isinstance(row.get("ttft_ms"), Mapping) else {}
        parity = row.get("parity") if isinstance(row.get("parity"), Mapping) else {}
        lines.append(
            f"| {c} | {row.get('eo.slots', '—')} | {row.get('aggregate_tok_s', '—')} | "
            f"{row.get('per_request_tok_s', '—')} | {ttft.get('p50', '—')} | {ttft.get('p95', '—')} | "
            f"{row.get('gpu_gib', '—')} | {parity.get('identical', '?')}/{parity.get('total', '?')} |"
        )
    failures = checks.get("failures") or []
    if failures:
        lines.append("")
        lines.append("**Failures:**")
        for reason in failures:
            lines.append(f"- {reason}")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--verify", type=Path, default=None, help="verify an existing JSON receipt and exit")
    p.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="allow --verify to accept synthetic offline CI receipts (default: hardware receipts only)",
    )
    p.add_argument("--self-test", action="store_true", help="run built-in CI negative & positive controls")
    p.add_argument("--worker", default="layer-splice/native/ls-worker-strata-q4", help="path to ls-worker-strata-q4 binary")
    p.add_argument("--mode", choices=("parity-test", "sweep"), default="parity-test", help="matched per-c worker runs (parity-test) or single-worker sweep")
    p.add_argument("--model", default="", help="path to .strata model pack (required for parity-test mode)")
    p.add_argument("--ple", default="", help="optional PLE GGUF path")
    p.add_argument("--prompts", default=str(DEFAULT_PROMPTS), help="prompts file (one comma/space token-ID list per line, >=8 lines)")
    p.add_argument("--concurrencies", default="1,2,4,8", help="comma-separated concurrency levels (default: 1,2,4,8)")
    p.add_argument("--gen", type=int, default=128, help="greedy tokens generated per request (default: 128)")
    p.add_argument("--kv", choices=("fp16", "int8"), default="fp16", help="KV cache format (default: fp16)")
    p.add_argument("--max-ctx", type=int, default=None, help="optional explicit max context override")
    p.add_argument("--gpu", type=int, default=0, help="CUDA device index (default: 0)")
    p.add_argument("--no-warmup", action="store_true", help="skip worker graph warmup")
    p.add_argument("--timeout", type=float, default=600.0, help="per-level subprocess timeout seconds")
    p.add_argument("--commit", default="", help="override tested commit SHA (default: git rev-parse HEAD)")
    p.add_argument("--min-c1-tps", type=float, default=DEFAULT_MIN_C1_AGG_TPS, help="minimum c=1 aggregate tok/s (floor: 60)")
    p.add_argument("--min-c8-tps", type=float, default=DEFAULT_MIN_C8_AGG_TPS, help="minimum c=8 aggregate tok/s (floor: 115)")
    p.add_argument("--out", type=Path, default=None, help="write JSON receipt to this path")
    p.add_argument("--json-stdout", action="store_true", help="print full receipt JSON to stdout")
    p.add_argument("--note", action="append", default=[], help="optional note to include in receipt")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.self_test:
        ok, _ = run_negative_controls(out=sys.stdout)
        return 0 if ok else 1

    if args.verify is not None:
        try:
            passed, checks = verify_receipt_file(
                args.verify,
                min_c1_agg_tps=args.min_c1_tps if args.min_c1_tps != DEFAULT_MIN_C1_AGG_TPS else None,
                min_c8_agg_tps=args.min_c8_tps if args.min_c8_tps != DEFAULT_MIN_C8_AGG_TPS else None,
                allow_synthetic=args.allow_synthetic,
            )
        except GateInputError as exc:
            print(f"G67 gate error: {exc}", file=sys.stderr)
            return 2
        status = "PASS" if passed else "FAIL"
        print(
            f"G67 receipt {args.verify}: {status} "
            f"(c1={checks['c1_aggregate_tok_s']} tok/s, c8={checks['c8_aggregate_tok_s']} tok/s, "
            f"parity={checks['parity_ratio']})"
        )
        for reason in checks["failures"]:
            print(f"  FAIL: {reason}", file=sys.stderr)
        return 0 if passed else 1

    try:
        rc, receipt = run_gate(args)
    except GateInputError as exc:
        print(f"G67 gate error: {exc}", file=sys.stderr)
        return 2

    if args.json_stdout:
        print(json.dumps(receipt, indent=2))
    else:
        print(format_summary(receipt), end="")
    return rc


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    sys.exit(main())
