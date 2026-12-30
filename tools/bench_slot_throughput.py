#!/usr/bin/env python3
"""Baseline concurrent agent-slot throughput at a cool thermal state (G29).

Sweeps the door's concurrent chat slots at 4, 8 and 16, and reports aggregate
tokens per second against the peak CPU and GPU temperature reached during each
step. "Slot" is the door's own unit: one in-flight chat completion, the thing
`ChatAdmissionGate.max_inflight` bounds and `splice/llamacpp/sandrunes_slots`
configures. A sweep at N slots runs N chats at once, so the figure is what the
door sustains while N agents are busy, not what one request does alone.

Cool state is a precondition, not a claim. The run refuses to start on a host
the OS already reports as throttled (exit 2, unless `--allow-warm`): a
throughput figure taken on a hot machine measures the machine's heat, not the
door's capacity. Between steps the sweep then waits `--cooldown` seconds and,
when a CPU temperature can be read, waits for the die to fall back within
`COOL_MARGIN_C` of where it started (bounded by `COOLDOWN_CAP_S`), so the 8-slot
step does not pay for the 4-slot step's heat. The thermal state each step
actually began in is recorded per step.

The temperature sources, each independently optional:

  CPU   /sys/class/hwmon/*/temp*_input, restricted to drivers that name a CPU
        (k10temp on AMD, coretemp on Intel, zenpower). Linux only.
  GPU   `nvidia-smi --query-gpu=temperature.gpu`, hottest card.

An absent source is reported as `null` with `source: unavailable`; it is never
filled in with a guess. A `peak_*_c` of null therefore means "this host gave no
reading", which the result distinguishes from a genuinely cool one by carrying
`temperatures.*.source` alongside it.

Usage, against a door that is up with the model under test:

  tools/bench_slot_throughput.py --door http://127.0.0.1:18092 \\
      --model qwen3-0.6b --slots 4,8,16 --requests 16 --max-tokens 128 \\
      --out slot-throughput.json

  tools/bench_slot_throughput.py --render slot-throughput.json   # CI job summary

Exit status is 0 when every slot count produced a measurement, 1 when any step
failed, and 2 when the host was too warm to start.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import platform
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
SCHEMA = "neuralsplice/slot-throughput-bench/v1"
DEFAULT_SLOTS = (4, 8, 16)
HWMON_ROOT = Path("/sys/class/hwmon")
COOL_MARGIN_C = 2.0     # a die within this of where the run started has shed the last step's heat
COOLDOWN_POLL_S = 0.5
COOLDOWN_CAP_S = 60.0   # never hold CI longer than this waiting for a die to shed heat


@dataclass(frozen=True)
class Reading:
    """One temperature sample. `celsius` is None when the host has no such sensor."""

    celsius: float | None
    source: str


@dataclass
class Tracker:
    """The peak over a step's samples, plus how many samples it actually saw."""

    source: str
    samples: list[float] = field(default_factory=list)

    def add(self, celsius: float | None) -> None:
        if celsius is not None:
            self.samples.append(celsius)

    @property
    def peak(self) -> float | None:
        return max(self.samples) if self.samples else None


def _read_temp(path: Path) -> float | None:
    """A hwmon `temp*_input` in millidegrees, as Celsius; None if it is not a number."""
    try:
        milli = float(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    # Some drivers report 0 for "no sensor"; a real CPU/GPU is never at 0 C under load.
    return milli / 1000.0 if math.isfinite(milli) and milli > 0 else None


def cpu_sensor(root: Path = HWMON_ROOT) -> Reading:
    """The hottest CPU package/die reading this host exposes, or an unexplained None.

    Only sensors whose driver names a CPU are considered: `k10temp` (AMD),
    `coretemp` (Intel) and `zenpower`. NVMe and other device sensors share the
    same hwmon tree and would otherwise be reported as the CPU's temperature.
    """
    if platform.system() != "Linux" or not root.is_dir():
        return Reading(None, "unavailable")
    cpu_names = ("k10temp", "coretemp", "zenpower", "cpu_thermal", "soc_thermal")
    hottest, driver = None, None
    for hwmon in sorted(root.glob("hwmon*")):
        try:
            name = (hwmon / "name").read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if not any(name.startswith(cpu) for cpu in cpu_names):
            continue
        for entry in sorted(hwmon.glob("temp*_input")):
            celsius = _read_temp(entry)
            if celsius is not None and (hottest is None or celsius > hottest):
                hottest, driver = celsius, name
    return Reading(hottest, f"hwmon:{driver}" if driver else "unavailable")


def gpu_telemetry() -> tuple[Reading, float | None]:
    """Independent maxima across cards. NVIDIA fan.speed is a target %, not RPM."""
    unavailable = Reading(None, "unavailable")
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,fan.speed", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return unavailable, None
    if done.returncode:
        return unavailable, None
    temperatures, fans = [], []
    for line in done.stdout.splitlines():
        temp, _, fan = line.partition(",")
        try:
            if 0 < (value := float(temp)) < math.inf:
                temperatures.append(value)
        except ValueError:
            pass
        try:
            if 0 <= (value := float(fan)) <= 100:
                fans.append(value)
        except ValueError:
            pass
    reading = Reading(max(temperatures), "nvidia-smi") if temperatures else unavailable
    return reading, max(fans, default=None)


def gpu_sensor() -> Reading:
    return gpu_telemetry()[0]


def fan_rpm(root: Path = HWMON_ROOT) -> int | None:
    """Fastest reported tachometer. A stopped fan really can report zero."""
    speeds = []
    for path in root.glob("hwmon*/fan[0-9]*_input"):
        try:
            speed = int(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if speed >= 0:
            speeds.append(speed)
    return max(speeds, default=None)


def sample(source: Callable[[], Reading]) -> Reading:
    """One sample, with a failed probe reported as absent rather than raised."""
    try:
        return source()
    except (OSError, ValueError, subprocess.SubprocessError):
        return Reading(None, "unavailable")


def throttle_state() -> str:
    """Whether the OS says it is throttling right now, reusing the Composer's own probe.

    Imported lazily so this tool runs with a bare interpreter (the render path
    and the tests do not need the Composer installed).
    """
    try:
        sys.path.insert(0, str(REPO / "composer" / "src"))
        from hccomposer.host_profile import thermal_state
    except ImportError:
        return "unknown"
    try:
        return thermal_state().value
    except (OSError, subprocess.SubprocessError, ValueError):
        return "unknown"


def cooled_to(
    baseline: float | None, cpu: Callable[[], Reading], *, cap_s: float = COOLDOWN_CAP_S,
    margin_c: float = COOL_MARGIN_C, poll_s: float = COOLDOWN_POLL_S,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Wait until the CPU is back near `baseline`, and say what actually happened.

    Charging step N+1 for step N's residual heat would make the sweep a
    measurement of its own order. A host with no CPU sensor, or a step that left
    the die at or below the baseline, is already cool: nothing to wait for. The
    wait is bounded so an idle machine that never sheds the last degree still
    finishes, and the returned word is what the caller records.
    """
    if baseline is None:
        return "no-sensor"
    waited = 0.0
    while waited < cap_s:
        current = sample(cpu).celsius
        if current is None or current <= baseline + margin_c:
            return "cool" if waited == 0 else f"cooled in {waited:.1f}s"
        sleep(poll_s)
        waited += poll_s
    return f"still warm after {waited:.0f}s"


def tokens_per_second(total_tokens: int, seconds: float) -> float | None:
    """Aggregate throughput: every slot's output tokens over the wall time they took.

    This is the number a slot sweep is for: it falls when more slots contend for
    the same engine, and it is the sum across slots, not a per-request average.
    """
    if seconds <= 0 or total_tokens <= 0:
        return None
    return total_tokens / seconds


def _post(url: str, body: Mapping[str, Any], timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _model_id(door: str, timeout: float) -> str:
    with urllib.request.urlopen(f"{door}/v1/models", timeout=timeout) as response:
        for entry in json.loads(response.read()).get("data") or []:
            model = (entry.get("id") or "").strip()
            if model:
                return model
    raise ValueError("the door lists no model id")


def _completion_tokens(payload: Mapping[str, Any]) -> int:
    """Output tokens from the usage block, falling back to the text when it is absent."""
    usage = payload.get("usage") or {}
    completion = usage.get("completion_tokens")
    if isinstance(completion, int):
        return completion
    choices = payload.get("choices") or []
    text = choices[0].get("message", {}).get("content") if choices else ""
    # Whitespace tokens are a floor, never a claim: the sweep reports usage when present.
    return len(str(text).split())


def run_slot_count(
    door: str, model: str, slots: int, requests: int, max_tokens: int, timeout: float,
    cooldown: float, cpu: Callable[[], Reading], gpu: Callable[[], Reading],
    *, baseline_cpu: float | None = None,
) -> dict[str, Any]:
    """Fire `requests` chats `slots` at a time and time the whole burst.

    Sampling runs on its own thread for the duration: a probe inside the request
    path would measure the probe. The burst is timed wall-clock from first submit
    to last result, so queueing behind the gate's own ceiling counts as the
    capacity this slot count actually delivered.
    """
    if cooldown > 0:
        time.sleep(cooldown)
    cooling = cooled_to(baseline_cpu, cpu)
    started_in = throttle_state()
    cpu_peak, gpu_peak = Tracker("cpu"), Tracker("gpu")
    stop = threading.Event()

    def watcher() -> None:
        while not stop.is_set():
            cpu_peak.add(sample(cpu).celsius)
            gpu_peak.add(sample(gpu).celsius)
            stop.wait(0.2)

    url = f"{door}/v1/chat/completions"
    body = {"messages": [{"role": "user", "content": "Write one sentence about the sea."}],
            "max_tokens": max_tokens, "temperature": 0}

    thread = threading.Thread(target=watcher, daemon=True)
    thread.start()
    started = time.perf_counter()
    tokens, failures = 0, 0
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=slots) as pool:
            futures = [pool.submit(_post, url, {**body, "model": model}, timeout) for _ in range(requests)]
            for future in concurrent.futures.as_completed(futures):
                try:
                    tokens += _completion_tokens(future.result())
                except (urllib.error.HTTPError, urllib.error.URLError, OSError, ValueError):
                    failures += 1
    finally:
        elapsed = time.perf_counter() - started
        stop.set()
        thread.join(timeout=5)

    rate = tokens_per_second(tokens, elapsed)
    return {
        "slots": slots, "requests": requests, "ok": requests - failures, "failed": failures,
        "tokens": tokens, "wall_s": round(elapsed, 3),
        "tokens_per_second": None if rate is None else round(rate, 3),
        "peak_cpu_c": None if cpu_peak.peak is None else round(cpu_peak.peak, 2),
        "peak_gpu_c": None if gpu_peak.peak is None else round(gpu_peak.peak, 2),
        "temperature_samples": {"cpu": len(cpu_peak.samples), "gpu": len(gpu_peak.samples)},
        "cooling": cooling, "thermal_state_at_start": started_in,
    }


def _commit() -> str:
    done = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return done.stdout.strip() or "unknown"


def verdict(steps: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Peak throughput, and where it stopped scaling.

    Scaling is reported as the ratio of a step's throughput to the peak so far.
    A ratio below 1.0 means that slot count produced less aggregate throughput
    than a smaller one already had, which is the saturation point this sweep
    exists to find. Steps that measured nothing are excluded.
    """
    measured = [step for step in steps if step.get("tokens_per_second")]
    if not measured:
        return {"best_slots": None, "best_tokens_per_second": None, "saturates_at": None, "steps_measured": 0}
    best = max(measured, key=lambda step: step["tokens_per_second"])
    saturates = None
    running = 0.0
    for step in measured:
        rate = step["tokens_per_second"]
        if rate < running:
            saturates = step["slots"]
            break
        running = rate
    return {
        "best_slots": best["slots"],
        "best_tokens_per_second": round(best["tokens_per_second"], 3),
        "saturates_at": saturates,
        "steps_measured": len(measured),
    }


def render(result: Mapping[str, Any]) -> str:
    summary, temperatures = result["summary"], result["temperatures"]
    host = result["host"]
    header = (
        f"Door `{result['door']}`, model `{result['model']}`, `{result['max_tokens']}` output tokens per chat, "
        f"`{result['requests']}` chats per step. Thermal state at start: **{result['thermal_state_at_start']}** "
        f"(required cool: {'yes' if result['require_cool'] else 'no'})."
    )
    lines = [f"### Concurrent agent-slot throughput: {host['system']} {host['machine']}", "", header, ""]
    if temperatures["cpu"]["source"] == "unavailable":
        lines.append("**No CPU temperature source on this host:** CPU peaks are null, not cool.")
    if temperatures["gpu"]["source"] == "unavailable":
        lines.append("**No GPU temperature source on this host:** GPU peaks are null, not cool.")
    lines += ["", "| Slots | Tokens | Wall (s) | Tokens/s | Peak CPU C | Peak GPU C | Failed |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for step in result["steps"]:
        rate = step["tokens_per_second"]
        cpu = "n/a" if step["peak_cpu_c"] is None else f"{step['peak_cpu_c']:.1f}"
        gpu = "n/a" if step["peak_gpu_c"] is None else f"{step['peak_gpu_c']:.1f}"
        lines.append(
            f"| {step['slots']} | {step['tokens']} | {step['wall_s']:.3f} | "
            f"{'n/a' if rate is None else f'{rate:.2f}'} | {cpu} | {gpu} | {step['failed']} |")
    if summary["best_slots"] is None:
        lines += ["", "**No step produced tokens.** Nothing here is a throughput measurement."]
    else:
        satur, best = summary["saturates_at"], summary["best_tokens_per_second"]
        if satur is None:
            tail = (f"Aggregate throughput was still rising at the largest slot count swept; the peak was "
                    f"**{best:.2f} tokens/s at {summary['best_slots']} slots**. No saturation point in this range.")
        else:
            tail = (f"Aggregate throughput stopped scaling at **{satur} slots**; the peak was "
                    f"**{best:.2f} tokens/s at {summary['best_slots']} slots**.")
        lines += ["", tail]
    lines += ["", (f"Commit `{result['commit'][:12]}`, {result['created_at']}. "
                   "Figures are for this host at this thermal state and are not a product guarantee.")]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--render", type=Path, metavar="RESULT", help="print a saved result as Markdown and exit")
    parser.add_argument("--door", help="the door base URL, e.g. http://127.0.0.1:18092")
    parser.add_argument("--model", help="the model id; defaults to the door's first /v1/models entry")
    parser.add_argument("--slots", default=",".join(str(count) for count in DEFAULT_SLOTS),
                        help="slot counts to sweep (default 4,8,16)")
    parser.add_argument("--requests", type=int, default=16, help="chats per step (default 16)")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--cooldown", type=float, default=5.0,
                        help="seconds to wait before each step, so heat from the last one is not charged to it")
    parser.add_argument("--allow-warm", action="store_true",
                        help="run even though the host is throttled; the result says so")
    parser.add_argument("--out", type=Path, help="write the JSON result here")
    parser.add_argument("--note", action="append", default=[], help="a condition to record in the result")
    args = parser.parse_args(argv)

    if args.render:
        print(render(json.loads(args.render.read_text(encoding="utf-8"))), end="")
        return 0
    if args.door is None:
        parser.error("--door is required")
    try:
        slots = [int(count) for count in args.slots.split(",")]
    except ValueError:
        parser.error("--slots takes comma-separated integers, e.g. 4,8,16")
    if not slots or min(slots) < 1 or min(args.requests, args.max_tokens, 1) < 1:
        parser.error("--slots, --requests and --max-tokens must be positive")

    door = args.door.rstrip("/")
    try:
        model = args.model or _model_id(door, args.timeout)
    except (OSError, urllib.error.URLError, ValueError) as error:
        print(f"the door did not answer: {error}", file=sys.stderr)
        return 1

    cpu_reading, gpu_reading = sample(cpu_sensor), sample(gpu_sensor)
    at_start = throttle_state()
    if at_start == "throttled" and not args.allow_warm:
        print("the host is already throttled; a cool-state baseline cannot be measured now. "
              "Let it cool, or pass --allow-warm to record a warm run.", file=sys.stderr)
        return 2

    steps = []
    for count in slots:
        step = run_slot_count(door, model, count, args.requests, args.max_tokens, args.timeout,
                              args.cooldown, cpu_sensor, gpu_sensor, baseline_cpu=cpu_reading.celsius)
        steps.append(step)
        rate = step["tokens_per_second"]
        print(f"slots={count} ok={step['ok']}/{step['requests']} {step['cooling']} "
              f"{'n/a' if rate is None else f'{rate:.2f} tok/s'} "
              f"wall={step['wall_s']:.2f}s", file=sys.stderr, flush=True)

    result = {
        "schema": SCHEMA,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": _commit(),
        "host": {"system": platform.system(), "machine": platform.machine(), "cpus": os.cpu_count()},
        "door": door, "model": model, "requests": args.requests, "max_tokens": args.max_tokens,
        "slots": slots, "require_cool": not args.allow_warm,
        "thermal_state_at_start": at_start,
        "temperatures": {
            "cpu": {"source": cpu_reading.source, "at_start_c": cpu_reading.celsius},
            "gpu": {"source": gpu_reading.source, "at_start_c": gpu_reading.celsius},
        },
        "notes": list(args.note), "summary": verdict(steps), "steps": steps,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(render(result), end="")
    return 0 if all(step["ok"] > 0 for step in steps) else 1


if __name__ == "__main__":
    sys.exit(main())
