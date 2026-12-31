"""Frostbite-style reward swapping without weakening correctness or resource gates.

Latency and VRAM are separate minimization objectives. Callers may swap the active reward,
but only exact raw FP32 output (0 ULP) admits an engine to the Pareto frontier.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from hccomposer import policy_tune


@dataclass(frozen=True)
class Measurement:
    name: str
    latency_s: float
    vram_bytes: int
    output: bytes | memoryview


@dataclass(frozen=True)
class Verdict:
    chosen: str | None
    frontier: tuple[str, ...]
    rejected: dict[str, str]


def _raw_fp32(value: bytes | memoryview) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, memoryview) and (value.itemsize == 1 or value.format == "f"):
        return value.tobytes()
    raise ValueError("FP32 output must be raw bytes or a float/byte memoryview")


def exact_fp32(reference: bytes | memoryview, output: bytes | memoryview) -> bool:
    reference_bytes, output_bytes = _raw_fp32(reference), _raw_fp32(output)
    return bool(output_bytes) and len(output_bytes) % 4 == 0 and output_bytes == reference_bytes


def _finite(value) -> bool:
    # math.isfinite converts to a C double, so a whole number past the float
    # range (a JSON like 10**400) raises OverflowError; that is invalid, not
    # a crash of the gate that exists to reject invalid metrics.
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _bounded_int(value) -> bool:
    # A VRAM byte count is a physical quantity; an integer past the float
    # range (a 10**400 from a mangled receipt) cannot come from hardware and
    # would poison the dominance comparisons, so it is invalid metrics like
    # any other out-of-range reading.
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _valid_metrics(engine: Measurement) -> bool:
    return (
        isinstance(engine.latency_s, (int, float)) and not isinstance(engine.latency_s, bool)
        and _finite(engine.latency_s) and engine.latency_s > 0
        and isinstance(engine.vram_bytes, int) and not isinstance(engine.vram_bytes, bool)
        and engine.vram_bytes >= 0 and _bounded_int(engine.vram_bytes)
    )


def _rejection(
    engine: Measurement, reference: bytes, latency_limit_s: float | None, vram_limit_bytes: int | None
) -> str | None:
    if not _valid_metrics(engine):
        return "invalid metrics"
    if not exact_fp32(reference, engine.output):
        return "0-ULP parity"
    if latency_limit_s is not None and engine.latency_s > latency_limit_s:
        return "latency limit"
    if vram_limit_bytes is not None and engine.vram_bytes > vram_limit_bytes:
        return "VRAM limit"
    return None


def _dominated(engine: Measurement, admitted: Sequence[Measurement]) -> bool:
    return any(
        other.latency_s <= engine.latency_s
        and other.vram_bytes <= engine.vram_bytes
        and (other.latency_s < engine.latency_s or other.vram_bytes < engine.vram_bytes)
        for other in admitted
        if other is not engine
    )


def _reward_key(engine: Measurement, reward: Literal["latency", "vram"]):
    return (engine.latency_s if reward == "latency" else engine.vram_bytes, engine.name)


def _validate(reference: bytes | memoryview, reward: str) -> bytes:
    reference_bytes = _raw_fp32(reference)
    if not reference_bytes or len(reference_bytes) % 4:
        raise ValueError("reference output must be non-empty FP32 bytes")
    if reward not in ("latency", "vram"):
        raise ValueError("reward must be latency or vram")
    return reference_bytes


def _valid_latency_limit(value: float | None) -> bool:
    return value is None or (
        not isinstance(value, bool) and isinstance(value, (int, float)) and _finite(value) and value >= 0
    )


def _valid_vram_limit(value: int | None) -> bool:
    return value is None or (not isinstance(value, bool) and isinstance(value, int) and value >= 0)


def _validate_limits(latency: float | None, vram: int | None) -> None:
    if not _valid_latency_limit(latency):
        raise ValueError("latency limits must be finite and nonnegative")
    if not _valid_vram_limit(vram):
        raise ValueError("VRAM limits must be finite nonnegative integers")


def _requests_flagship_failover(recovery: Any | None) -> bool:
    if recovery is None:
        return False
    action = getattr(recovery, "action", None)
    if getattr(action, "name", None) == "FAILOVER_FLAGSHIP" or action == "FAILOVER_FLAGSHIP":
        return True
    to_flags = getattr(recovery, "to_advisory_flags", None)
    return bool(callable(to_flags) and to_flags().get("failover_flagship"))


def select(
    engines: list[Measurement],
    *,
    reference_output: bytes | memoryview,
    reward: Literal["latency", "vram"],
    latency_limit_s: float | None = None,
    vram_limit_bytes: int | None = None,
    recovery: Any | None = None,
    flagship_name: str | None = None,
) -> Verdict:
    """Select one exactly equivalent engine; lower latency/VRAM break each other's ties."""
    reference = _validate(reference_output, reward)
    _validate_limits(latency_limit_s, vram_limit_bytes)
    duplicates = {name for name, count in Counter(engine.name for engine in engines).items() if count > 1}
    admitted: list[Measurement] = []
    rejected: dict[str, str] = {}
    for engine in engines:
        reason = (
            "duplicate engine" if engine.name in duplicates
            else _rejection(engine, reference, latency_limit_s, vram_limit_bytes)
        )
        if reason is None:
            admitted.append(engine)
        else:
            rejected[engine.name] = reason
    frontier = [engine for engine in admitted if not _dominated(engine, admitted)]
    for engine in admitted:
        if engine not in frontier:
            rejected[engine.name] = "dominated"
    if not frontier:
        return Verdict(None, (), rejected)
    if flagship_name is not None and _requests_flagship_failover(recovery):
        flagship = next((engine for engine in admitted if engine.name == flagship_name), None)
        if flagship is not None:
            rejected.pop(flagship.name, None)
            if flagship not in frontier:
                frontier.append(flagship)
            return Verdict(flagship.name, tuple(engine.name for engine in frontier), rejected)
    chosen = min(frontier, key=lambda engine: _reward_key(engine, reward))
    return Verdict(chosen.name, tuple(engine.name for engine in frontier), rejected)


def tune(
    *,
    candidates: Sequence[str],
    bench: policy_tune.Bench,
    parity: policy_tune.Parity,
    reward: Literal["latency", "vram"],
    vram: Callable[[str], int] | None = None,
    output_bits: Callable[[str], bytes | memoryview] | None = None,
    reference_bits: bytes | memoryview | None = None,
    latency_limit_s: float | None = None,
    vram_limit_bytes: int | None = None,
    model: str = "",
    host: str = "",
) -> policy_tune.Tuned:
    """Reuse the real policy bench/parity loop, then swap latency/VRAM rewards exactly."""
    if vram is None or output_bits is None or reference_bits is None:
        raise ValueError("reward-swap gates require vram and raw FP32 reference/output measurements")
    reference = _validate(reference_bits, reward)
    _validate_limits(latency_limit_s, vram_limit_bytes)
    counts = Counter(candidates)
    exact, rejected = [], {}
    for config in dict.fromkeys(candidates):
        if counts[config] > 1:
            rejected[config] = ("duplicate engine",)
        elif exact_fp32(reference, output_bits(config)):
            exact.append(config)
        else:
            rejected[config] = ("0-ULP parity",)
    tuned = policy_tune.tune(candidates=exact, bench=bench, parity=parity, model=model, host=host)
    rows, measured = [], []
    for row in tuned.profile["candidates"]:
        config = row["config"]
        memory = vram(config)
        rows.append({**row, "vram_bytes": memory, "zero_ulp": True})
        measured.append(Measurement(config, row["total_s"], memory, reference))
    verdict = select(
        measured,
        reference_output=reference,
        reward=reward,
        latency_limit_s=latency_limit_s,
        vram_limit_bytes=vram_limit_bytes,
    )
    rejected.update(tuned.rejected)
    rejected.update({name: (reason,) for name, reason in verdict.rejected.items()})
    invalid = {name for name, reason in verdict.rejected.items() if reason == "invalid metrics"}
    rows = [row for row in rows if row["config"] not in invalid]
    profile = {**tuned.profile, "objective": reward, "chosen": verdict.chosen, "candidates": rows}
    return policy_tune.Tuned(verdict.chosen, profile, rejected, tuned.unverified)
