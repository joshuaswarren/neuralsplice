#!/usr/bin/env python3
"""Measure sustained SandRunes slot rates across a thermal threshold (G29).

Run on the engine host against an idle Composer door with sandrunes_slots:
  python3 tools/bench_sandrunes_thermal.py --mode sustained-gate \\
      --door http://127.0.0.1:18092 --model MODEL --slots 4,8,16 \\
      --seconds 300 --out thermal.json

Two modes:
  sustained-gate   CI regression gate: sweeps 4/8/16 slots for 300 s, records
                   peak CPU/GPU temperature per slot, and fails if any slot
                   exceeds the device thermal throttle level or drops below 90%
                   of its baseline throughput at the lowest temperature reading.
  cross-threshold  Comparison mode: requires a cool-to-hot crossing and a hot
                   rate below 90% of the initial cool rate at every width.

No heating loop, fan control or changes to admission. Missing telemetry and
safety stops are never passes.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import threading
import time
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import bench_slot_throughput as bench

sys.path.insert(0, str(bench.REPO / "composer" / "src"))
from hccomposer.sandrunes import output_tokens

POLL_S = 0.5
MIN_SLOT_SECONDS = 5.0
MAX_HOT_RATIO = 0.90
MIN_SUSTAINED_RATIO = 0.90
DEFAULT_SECONDS = 300
STOP_C = {"cpu_c": 95, "gpu_c": 90}


@dataclass
class Band:
    hot: bool
    start: float
    end: float
    peak_active: int = 0


@dataclass(frozen=True)
class Chat:
    start: float
    end: float
    tokens: int


@dataclass(frozen=True)
class Sample:
    ts: float
    cpu_c: float | None
    gpu_c: float | None
    fan_rpm: int | None
    nvidia_fan_pct: float | None
    thermal_state: str = "unknown"


def compare(bands: list[Band], agents: list[list[Chat]]) -> dict:
    """Use only chats bracketed by like samples. Never assign a crossing chat
    to its final temperature, or count the drain after the load stops.
    """
    result = {}
    for hot, name in ((False, "cool"), (True, "hot")):
        # Compare against the initial cool period, not recovery after throttling.
        windows = [b for b in bands if b.hot] if hot else bands[:1]
        tokens = 0
        busy = 0.0
        count = 0
        measured = 0
        for chats in agents:
            seconds = 0.0
            for chat in chats:
                if any(b.start <= chat.start < chat.end <= b.end for b in windows):
                    seconds += chat.end - chat.start
                    tokens += chat.tokens
                    count += 1
            busy += seconds
            measured += seconds >= MIN_SLOT_SECONDS
        result[name] = {
            "peak_active": max((b.peak_active for b in windows), default=0),
            "measured_agents": measured, "chats": count, "tokens": tokens, "slot_seconds": busy,
            "tokens_per_slot_second": tokens / busy if busy else None,
        }
    cool, hot = result["cool"], result["hot"]
    if (cool["peak_active"] != len(agents) or not hot["peak_active"]
            or min(cool["measured_agents"], hot["measured_agents"]) != len(agents)):
        return {**result, "status": "inconclusive", "hot_to_cool": None}
    # Avoid turning an exact 90% tie into a pass through two rounded divisions.
    ratio = (hot["tokens"] * cool["slot_seconds"]) / (cool["tokens"] * hot["slot_seconds"])
    return {**result, "hot_to_cool": ratio, "status": "pass" if ratio < MAX_HOT_RATIO else "fail"}


def sample_exceeds_throttle(sample: Sample, limits: Mapping[str, float]) -> bool:
    """True when the OS reports throttling or a sensor reaches its throttle ceiling."""
    if sample.thermal_state == "throttled":
        return True
    return any(
        (value := getattr(sample, key)) is not None and value >= limit
        for key, limit in limits.items()
    )


def _chat_samples(chat: Chat, samples: Sequence[Sample]) -> list[Sample]:
    in_chat = [s for s in samples if chat.start <= s.ts <= chat.end]
    if in_chat:
        return in_chat
    preceding = [s for s in samples if s.ts <= chat.start]
    if preceding:
        return [preceding[-1]]
    return [min(samples, key=lambda s: abs(s.ts - chat.start))] if samples else []


def _thermal_score(cpu_c: float | None, gpu_c: float | None, limits: Mapping[str, float]) -> float:
    parts = []
    if cpu_c is not None:
        parts.append(cpu_c / limits["cpu_c"])
    if gpu_c is not None:
        parts.append(gpu_c / limits["gpu_c"])
    return max(parts) if parts else 0.0


def _ratio_below_floor(tokens: int, seconds: float, base_tokens: int, base_seconds: float) -> bool:
    # Exact 90% floor: avoids classifying a 90.0% tie as a drop due to rounding.
    return 10 * tokens * base_seconds < 9 * base_tokens * seconds


def _rate_sum(items: Sequence[tuple[Chat, float | None, float | None]]) -> tuple[int, float]:
    return sum(c.tokens for c, _, _ in items), sum(c.end - c.start for c, _, _ in items)


def _pick_temp_band(
    items: Sequence[tuple[Chat, float | None, float | None]],
    limits: Mapping[str, float],
    *,
    lowest: bool,
) -> list[tuple[Chat, float | None, float | None]]:
    """Select chats within COOL_MARGIN_C of the lowest (or highest) observed CPU/GPU reading."""
    choose = min if lowest else max
    cpu_ref = choose((cpu for _, cpu, _ in items if cpu is not None), default=None)
    gpu_ref = choose((gpu for _, _, gpu in items if gpu is not None), default=None)
    margin = bench.COOL_MARGIN_C
    band = [
        item for item in items
        if (cpu_ref is None or (item[1] is not None and (item[1] <= cpu_ref + margin if lowest else item[1] >= cpu_ref - margin)))
        and (gpu_ref is None or (item[2] is not None and (item[2] <= gpu_ref + margin if lowest else item[2] >= gpu_ref - margin)))
    ]
    if band:
        return band
    score_ref = choose(_thermal_score(cpu, gpu, limits) for _, cpu, gpu in items)
    return [
        item for item in items
        if (_thermal_score(item[1], item[2], limits) <= score_ref + 0.02 if lowest
            else _thermal_score(item[1], item[2], limits) >= score_ref - 0.02)
    ]


def _evaluate_slot(
    slot_idx: int,
    chats: Sequence[Chat],
    samples: Sequence[Sample],
    limits: Mapping[str, float],
    deadline: float,
) -> dict[str, Any]:
    slot_samples = [s for chat in chats for s in _chat_samples(chat, samples)]
    peak_cpu = max((s.cpu_c for s in slot_samples if s.cpu_c is not None), default=None)
    peak_gpu = max((s.gpu_c for s in slot_samples if s.gpu_c is not None), default=None)
    min_cpu = min((s.cpu_c for s in slot_samples if s.cpu_c is not None), default=None)
    min_gpu = min((s.gpu_c for s in slot_samples if s.gpu_c is not None), default=None)
    throttle_exceeded = any(sample_exceeds_throttle(s, limits) for s in slot_samples)

    measured = [c for c in chats if c.end <= deadline and c.end > c.start]
    failures = ["thermal_throttle_exceeded"] if throttle_exceeded else []
    if not measured:
        failures.append("no_in_window_chats")
        return {
            "slot": slot_idx, "chats": 0, "tokens": 0, "slot_seconds": 0.0,
            "tokens_per_second": None, "baseline_tokens_per_second": None,
            "sustained_to_baseline_ratio": None, "min_throughput_ratio": None,
            "peak_cpu_c": peak_cpu, "peak_gpu_c": peak_gpu,
            "min_cpu_c": min_cpu, "min_gpu_c": min_gpu,
            "throttle_exceeded": throttle_exceeded, "failures": failures, "status": "fail",
        }

    tagged = []
    for chat in measured:
        cs = _chat_samples(chat, samples)
        tagged.append((
            chat,
            max((s.cpu_c for s in cs if s.cpu_c is not None), default=None),
            max((s.gpu_c for s in cs if s.gpu_c is not None), default=None),
        ))
    baseline_band = _pick_temp_band(tagged, limits, lowest=True)
    baseline_ids = {id(item[0]) for item in baseline_band}
    elevated = [item for item in tagged if id(item[0]) not in baseline_ids]
    peak_band = _pick_temp_band(elevated, limits, lowest=False) if elevated else []

    total_tokens, total_seconds = _rate_sum(tagged)
    base_tokens, base_seconds = _rate_sum(baseline_band)
    sustained_ratio = (total_tokens * base_seconds) / (base_tokens * total_seconds)
    ratios = [sustained_ratio]
    dropped = _ratio_below_floor(total_tokens, total_seconds, base_tokens, base_seconds)
    for band in (elevated, peak_band):
        if band:
            b_tokens, b_seconds = _rate_sum(band)
            ratios.append((b_tokens * base_seconds) / (base_tokens * b_seconds))
            dropped |= _ratio_below_floor(b_tokens, b_seconds, base_tokens, base_seconds)
    if dropped:
        failures.append("throughput_below_90pct_baseline")

    return {
        "slot": slot_idx, "chats": len(measured), "tokens": total_tokens, "slot_seconds": total_seconds,
        "tokens_per_second": total_tokens / total_seconds,
        "baseline_tokens_per_second": base_tokens / base_seconds,
        "sustained_to_baseline_ratio": sustained_ratio,
        "min_throughput_ratio": min(ratios),
        "peak_cpu_c": peak_cpu, "peak_gpu_c": peak_gpu,
        "min_cpu_c": min_cpu, "min_gpu_c": min_gpu,
        "throttle_exceeded": throttle_exceeded,
        "failures": failures,
        "status": "fail" if failures else "pass",
    }


def evaluate_sustained_slots(
    samples: Sequence[Sample],
    agents: Sequence[Sequence[Chat]],
    limits: Mapping[str, float],
    *,
    deadline: float,
    peak_active: int,
) -> dict[str, Any]:
    """Evaluate every concurrent slot against throttle limits and 90% of lowest-temp baseline."""
    per_slot = [_evaluate_slot(idx, chats, samples, limits, deadline) for idx, chats in enumerate(agents)]
    throttled_slots = [s["slot"] for s in per_slot if s["throttle_exceeded"]]
    degraded_slots = [s["slot"] for s in per_slot if "throughput_below_90pct_baseline" in s["failures"]]
    any_slot_failed = any(s["status"] == "fail" for s in per_slot)
    step_failures = []
    if peak_active != len(agents):
        step_failures.append("insufficient_concurrency")
    if throttled_slots:
        step_failures.append("thermal_throttle_exceeded")
    if degraded_slots:
        step_failures.append("throughput_below_90pct_baseline")
    if any("no_in_window_chats" in s["failures"] for s in per_slot):
        step_failures.append("no_in_window_chats")
    status = "fail" if any_slot_failed else "inconclusive" if peak_active != len(agents) else "pass"
    min_ratios = [s["min_throughput_ratio"] for s in per_slot if s["min_throughput_ratio"] is not None]
    return {
        "peak_active": peak_active,
        "min_cpu_c": min((s["min_cpu_c"] for s in per_slot if s["min_cpu_c"] is not None), default=None),
        "min_gpu_c": min((s["min_gpu_c"] for s in per_slot if s["min_gpu_c"] is not None), default=None),
        "min_slot_ratio": min(min_ratios) if min_ratios else None,
        "throttled_slots": throttled_slots,
        "degraded_slots": degraded_slots,
        "per_slot": per_slot,
        "failures": step_failures,
        "status": status,
    }


def sensors() -> dict:
    gpu, percent = bench.gpu_telemetry()
    return {"cpu_c": bench.cpu_sensor().celsius, "gpu_c": gpu.celsius,
            "fan_rpm": bench.fan_rpm(), "nvidia_fan_pct": percent}


def device_thermal_state() -> str:
    return bench.throttle_state()


def observe(
    step: dict,
    limits: dict,
    *,
    preflight: bool = False,
    require_fan: bool = True,
    check_os_throttle: bool = False,
) -> tuple[bool, Sample]:
    reading = sensors()
    tstate = device_thermal_state() if check_os_throttle else "unknown"
    # Keep only the last preflight sample; earlier cooldown peaks belong to the previous load.
    step["samples"] = 1 if preflight else step["samples"] + 1
    for key, value in reading.items():
        peak = "peak_" + key
        if value is None and step.get(peak) is not None:
            raise ValueError(f"lost {key} telemetry")
        if preflight or step.get(peak) is None or (value is not None and value > step[peak]):
            step[peak] = value
    if reading["cpu_c"] is None and reading["gpu_c"] is None:
        raise ValueError("no CPU or GPU temperature telemetry")
    if require_fan and reading["fan_rpm"] is None and reading["nvidia_fan_pct"] is None:
        raise ValueError("no hwmon fan RPM or NVIDIA fan speed telemetry")
    for key, cutoff in STOP_C.items():
        if reading[key] is not None and reading[key] >= cutoff:
            raise ValueError(f"safety stop: {key} reached {cutoff} C")
    sample = Sample(
        ts=time.monotonic(),
        cpu_c=reading["cpu_c"],
        gpu_c=reading["gpu_c"],
        fan_rpm=reading["fan_rpm"],
        nvidia_fan_pct=reading["nvidia_fan_pct"],
        thermal_state=tstate,
    )
    return sample_exceeds_throttle(sample, limits), sample


def telemetry(door: str) -> dict:
    with urllib.request.urlopen(door + "/v1/telemetry", timeout=3) as response:
        data = json.load(response)
    for key in ("concurrent_agent_slots", "slot_admissions_total", "completion_tokens_total"):
        if not isinstance(data, dict) or type(data.get(key)) is not int or data[key] < 0:
            raise ValueError(f"invalid SandRunes telemetry: {key}")
    return data


def run_step(args: argparse.Namespace, step: dict, limits: dict) -> None:
    slots = step["slots"]
    sustained_gate = getattr(args, "mode", "cross-threshold") == "sustained-gate"
    # A new width needs its own cool reference. Never keep loading to force a crossing.
    until = time.monotonic() + bench.COOLDOWN_CAP_S
    while True:
        hot, preflight_sample = observe(
            step, limits, preflight=True, require_fan=not sustained_gate, check_os_throttle=sustained_gate,
        )
        if not hot:
            break
        if time.monotonic() >= until:
            raise ValueError("still hot before load; no cool reference")
        time.sleep(POLL_S)
    before = telemetry(args.door)
    if before["concurrent_agent_slots"]:
        raise ValueError("the SandRunes door is not idle")
    stop = threading.Event()
    body = {"model": args.model, "max_tokens": args.max_tokens, "temperature": 0, "stream": False,
            "messages": [{"role": "user", "content": "Count from 1 to 1000 in words, one number per line."}]}

    def agent() -> list[Chat]:
        chats = []
        try:
            while not stop.is_set() and (start := time.monotonic()) < deadline:
                reply = bench._post(args.door + "/v1/chat/completions", body, args.timeout)
                tokens = output_tokens(reply) if isinstance(reply, dict) and not reply.get("error") else None
                if not tokens:
                    raise ValueError("chat failed or missing engine-reported output tokens")
                chats.append(Chat(start, time.monotonic(), tokens))
            return chats
        except Exception:
            stop.set()
            raise

    started = time.monotonic()
    deadline = started + args.seconds
    bands = [Band(False, started, started)]
    samples = [Sample(started, preflight_sample.cpu_c, preflight_sample.gpu_c,
                      preflight_sample.fan_rpm, preflight_sample.nvidia_fan_pct, preflight_sample.thermal_state)]
    peak_active = 0
    with ThreadPoolExecutor(max_workers=slots) as pool:
        jobs = [pool.submit(agent) for _ in range(slots)]
        try:
            while not stop.wait(POLL_S):
                hot, sample = observe(
                    step, limits, require_fan=not sustained_gate, check_os_throttle=sustained_gate,
                )
                now = sample.ts
                samples.append(sample)
                active = telemetry(args.door)["concurrent_agent_slots"]
                if active > slots:
                    raise ValueError("unrelated traffic on the SandRunes door")
                if bands[-1].hot != hot:
                    bands.append(Band(hot, now, now))
                band = bands[-1]
                band.end = min(now, deadline)
                if now < deadline:
                    band.peak_active = max(band.peak_active, active)
                    peak_active = max(peak_active, active)
                if all(job.done() for job in jobs):
                    break
        finally:
            stop.set()
        agents = [job.result() for job in jobs]
    after = telemetry(args.door)
    if not all(agents):
        raise ValueError("not every agent completed a chat")
    elapsed = max(row[-1].end for row in agents) - started
    chats = sum(len(row) for row in agents)
    tokens = sum(chat.tokens for row in agents for chat in row)
    step.update(chats=chats, tokens=tokens, wall_s=elapsed, tokens_per_second=tokens / elapsed,
                admissions=after["slot_admissions_total"] - before["slot_admissions_total"],
                reported_tokens=after["completion_tokens_total"] - before["completion_tokens_total"])
    if (after["concurrent_agent_slots"] or step["admissions"] != chats or step["reported_tokens"] != tokens):
        raise ValueError("SandRunes counters disagree: wrong route, restart or unrelated traffic")
    if sustained_gate:
        step.update(evaluate_sustained_slots(samples, agents, limits, deadline=deadline, peak_active=peak_active))
    else:
        step.update(compare(bands, agents))


def _fmt_temp(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def render(result: Mapping[str, Any]) -> str:
    mode = result.get("mode", "cross-threshold")
    host = result["host"]
    limits = result["hot_at"]
    status = str(result.get("status", "unknown")).upper()
    lines = [
        f"### Sustained SandRunes thermal benchmark ({mode}): {host['system']} {host['machine']} — **{status}**",
        "",
        (f"Door `{result['door']}`, model `{result['model']}`, duration `{result['seconds']}s` per width, "
         f"throttle limits CPU `{limits['cpu_c']} °C` / GPU `{limits['gpu_c']} °C`."),
        "",
        "| Slots | Chats | Tokens | Wall (s) | Tok/s | Peak CPU C | Peak GPU C | Ratio | Status |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for step in result.get("steps", []):
        rate = step.get("tokens_per_second")
        wall = step.get("wall_s")
        ratio = step.get("min_slot_ratio") if mode == "sustained-gate" else step.get("hot_to_cool")
        lines.append(
            f"| {step['slots']} | {step.get('chats', 0)} | {step.get('tokens', 0)} | "
            f"{'n/a' if wall is None else f'{wall:.1f}'} | {'n/a' if rate is None else f'{rate:.2f}'} | "
            f"{_fmt_temp(step.get('peak_cpu_c'))} | {_fmt_temp(step.get('peak_gpu_c'))} | "
            f"{'n/a' if ratio is None else f'{ratio:.3f}'} | {step.get('status', 'unknown')} |"
        )
    if mode == "sustained-gate":
        for step in result.get("steps", []):
            per_slot = step.get("per_slot") or []
            if not per_slot:
                continue
            lines += [
                "",
                f"#### {step['slots']} concurrent slots (per-slot thermal & throughput)",
                "",
                "| Slot | Chats | Tok/s | Baseline Tok/s | Min Ratio | Peak CPU C | Peak GPU C | Throttled | Status |",
                "|---:|---:|---:|---:|---:|---:|---:|---|---|",
            ]
            for slot in per_slot:
                tps = slot.get("tokens_per_second")
                base = slot.get("baseline_tokens_per_second")
                mratio = slot.get("min_throughput_ratio")
                lines.append(
                    f"| {slot['slot']} | {slot['chats']} | "
                    f"{'n/a' if tps is None else f'{tps:.2f}'} | {'n/a' if base is None else f'{base:.2f}'} | "
                    f"{'n/a' if mratio is None else f'{mratio:.3f}'} | "
                    f"{_fmt_temp(slot.get('peak_cpu_c'))} | {_fmt_temp(slot.get('peak_gpu_c'))} | "
                    f"{'yes' if slot.get('throttle_exceeded') else 'no'} | {slot['status']} |"
                )
    lines += ["", f"Commit `{result['commit'][:12]}`, {result['created_at']}."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--render", type=Path, metavar="RESULT", help="print a saved result as Markdown and exit")
    parser.add_argument("--mode", choices=("cross-threshold", "sustained-gate"), default="cross-threshold",
                        help="sustained-gate fails on throttle or <90%% drop; cross-threshold checks a hot drop")
    parser.add_argument("--door", default="http://127.0.0.1:18092")
    parser.add_argument("--model", help="explicit SandRunes model id, not auto")
    parser.add_argument("--slots", default=",".join(str(count) for count in bench.DEFAULT_SLOTS),
                        help="slot counts to sweep (default 4,8,16)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seconds", type=int, default=DEFAULT_SECONDS, help="sustained load per width (default 300)")
    parser.add_argument("--timeout", type=int, default=60, help="per-chat socket timeout in seconds")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--cpu-c", type=int, default=90, help="hot/throttle CPU threshold (max 90 C)")
    parser.add_argument("--gpu-c", type=int, default=85, help="hot/throttle GPU threshold (max 85 C)")
    args = parser.parse_args(argv)

    if args.render:
        print(render(json.loads(args.render.read_text(encoding="utf-8"))), end="")
        return 0
    if not args.model or not args.out:
        parser.error("--model and --out are required unless --render is set")
    try:
        slot_counts = [int(count) for count in args.slots.split(",")]
    except ValueError:
        parser.error("--slots takes comma-separated integers, e.g. 4,8,16")
    if not slot_counts or min(slot_counts) < 1:
        parser.error("--slots must contain positive integers")
    args.door = args.door.rstrip("/")
    url = urlsplit(args.door)
    if url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1", "::1"}:
        parser.error("use a loopback door on the monitored engine host")
    if not (0 < args.cpu_c <= 90 and 0 < args.gpu_c <= 85):
        parser.error("hot thresholds must be positive and no higher than 90 C CPU / 85 C GPU")
    if min(args.seconds, args.timeout, args.max_tokens) <= 0:
        parser.error("seconds, timeout and max-tokens must be positive")
    result = {
        "schema": "neuralsplice/sandrunes-thermal/v1", "mode": args.mode, "commit": bench._commit(),
        "created_at": datetime.now(UTC).isoformat(), "model": args.model, "door": args.door,
        "host": {"system": platform.system(), "machine": platform.machine()},
        "sensors": {"cpu_c": "hwmon", "gpu_c": "nvidia-smi", "fan_rpm": "hwmon",
                    "nvidia_fan_pct": "nvidia-smi fan.speed (target %)"},
        "slots": slot_counts, "seconds": args.seconds, "max_tokens": args.max_tokens, "timeout": args.timeout,
        "hot_at": {"cpu_c": args.cpu_c, "gpu_c": args.gpu_c}, "stop_at": STOP_C,
        "hot_ratio_below": MAX_HOT_RATIO, "min_sustained_ratio": MIN_SUSTAINED_RATIO,
        "min_seconds_per_agent_per_band": MIN_SLOT_SECONDS,
        "steps": [], "status": "incomplete",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for slots in slot_counts:
        step = {"slots": slots, "samples": 0}
        result["steps"].append(step)
        # Never leave an old passing receipt behind if the host goes away mid-run.
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        try:
            run_step(args, step, result["hot_at"])
        except (ValueError, OSError, HTTPException) as exc:
            step.update(status="aborted", error=str(exc))
            result["status"] = "aborted"
            break
    else:
        statuses = {s["status"] for s in result["steps"]}
        result["status"] = "fail" if "fail" in statuses else "inconclusive" if "inconclusive" in statuses else "pass"
    receipt = json.dumps(result, indent=2, allow_nan=False)
    args.out.write_text(receipt + "\n")
    print(receipt)
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
