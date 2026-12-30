#!/usr/bin/env python3
"""Measure SandRunes under sustained load, not saturation across different widths.

Run on the engine host against an idle Composer door with sandrunes_slots:
  python3 tools/bench_sandrunes_thermal.py --door http://127.0.0.1:18092 \\
      --model MODEL --seconds 120 --out thermal.json

No heating loop, fan control or changes to admission. Only a measured drop at
all three widths exits zero; missing evidence and safety stops are not passes.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlsplit

import bench_slot_throughput as bench

sys.path.insert(0, str(bench.REPO / "composer" / "src"))
from hccomposer.sandrunes import output_tokens

POLL_S = 0.5
MIN_SLOT_SECONDS = 5.0
MAX_HOT_RATIO = 0.90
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


def sensors() -> dict:
    gpu, percent = bench.gpu_telemetry()
    return {"cpu_c": bench.cpu_sensor().celsius, "gpu_c": gpu.celsius,
            "fan_rpm": bench.fan_rpm(), "nvidia_fan_pct": percent}


def observe(step: dict, limits: dict, *, preflight: bool = False) -> bool:
    reading = sensors()
    # Keep only the last preflight sample; earlier cooldown peaks belong to the previous load.
    step["samples"] = 1 if preflight else step["samples"] + 1
    for key, value in reading.items():
        peak = "peak_" + key
        if value is None and step.get(peak) is not None:
            raise ValueError(f"lost {key} telemetry")
        if preflight or step.get(peak) is None or value > step[peak]:
            step[peak] = value
    if reading["cpu_c"] is None and reading["gpu_c"] is None:
        raise ValueError("no CPU or GPU temperature telemetry")
    if reading["fan_rpm"] is None and reading["nvidia_fan_pct"] is None:
        raise ValueError("no hwmon fan RPM or NVIDIA fan speed telemetry")
    for key, cutoff in STOP_C.items():
        if reading[key] is not None and reading[key] >= cutoff:
            raise ValueError(f"safety stop: {key} reached {cutoff} C")
    return any(reading[key] is not None and reading[key] >= limit for key, limit in limits.items())


def telemetry(door: str) -> dict:
    with urllib.request.urlopen(door + "/v1/telemetry", timeout=3) as response:
        data = json.load(response)
    for key in ("concurrent_agent_slots", "slot_admissions_total", "completion_tokens_total"):
        if not isinstance(data, dict) or type(data.get(key)) is not int or data[key] < 0:
            raise ValueError(f"invalid SandRunes telemetry: {key}")
    return data


def run_step(args: argparse.Namespace, step: dict, limits: dict) -> None:
    slots = step["slots"]
    # A new width needs its own cool reference. Never keep loading to force a crossing.
    until = time.monotonic() + bench.COOLDOWN_CAP_S
    while observe(step, limits, preflight=True):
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
    with ThreadPoolExecutor(max_workers=slots) as pool:
        jobs = [pool.submit(agent) for _ in range(slots)]
        try:
            while not stop.wait(POLL_S):
                hot = observe(step, limits)
                now = time.monotonic()
                active = telemetry(args.door)["concurrent_agent_slots"]
                if active > slots:
                    raise ValueError("unrelated traffic on the SandRunes door")
                if bands[-1].hot != hot:
                    bands.append(Band(hot, now, now))
                band = bands[-1]
                band.end = min(now, deadline)
                if now < deadline:
                    band.peak_active = max(band.peak_active, active)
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
    step.update(compare(bands, agents))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--door", default="http://127.0.0.1:18092")
    parser.add_argument("--model", required=True, help="explicit SandRunes model id, not auto")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seconds", type=int, default=120, help="sustained load per width")
    parser.add_argument("--timeout", type=int, default=60, help="per-chat socket timeout in seconds")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--cpu-c", type=int, default=90, help="hot CPU threshold (max 90 C)")
    parser.add_argument("--gpu-c", type=int, default=85, help="hot GPU threshold (max 85 C)")
    args = parser.parse_args(argv)
    args.door = args.door.rstrip("/")
    url = urlsplit(args.door)
    if url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1", "::1"}:
        parser.error("use a loopback door on the monitored engine host")
    if not (0 < args.cpu_c <= 90 and 0 < args.gpu_c <= 85):
        parser.error("hot thresholds must be positive and no higher than 90 C CPU / 85 C GPU")
    if min(args.seconds, args.timeout, args.max_tokens) <= 0:
        parser.error("seconds, timeout and max-tokens must be positive")
    result = {
        "schema": "neuralsplice/sandrunes-thermal/v1", "commit": bench._commit(),
        "created_at": datetime.now(UTC).isoformat(), "model": args.model, "door": args.door,
        "host": {"system": platform.system(), "machine": platform.machine()},
        "sensors": {"cpu_c": "hwmon", "gpu_c": "nvidia-smi", "fan_rpm": "hwmon",
                    "nvidia_fan_pct": "nvidia-smi fan.speed (target %)"},
        "seconds": args.seconds, "max_tokens": args.max_tokens, "timeout": args.timeout,
        "hot_at": {"cpu_c": args.cpu_c, "gpu_c": args.gpu_c}, "stop_at": STOP_C,
        "hot_ratio_below": MAX_HOT_RATIO, "min_seconds_per_agent_per_band": MIN_SLOT_SECONDS,
        "steps": [], "status": "incomplete",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for slots in bench.DEFAULT_SLOTS:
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
