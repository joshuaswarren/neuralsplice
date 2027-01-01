#!/usr/bin/env python3
"""Benchmark concurrent agents with a shared prefix against unshared prefixes.

Drives one OpenAI-compatible ``/v1/completions`` server (the NeuralSplice door
on ``:18092``, or a llama.cpp ``llama-server`` / ``ls-worker-llamacpp`` engine)
with 1, 4, 8 and 16 *concurrent agents* (parallel server slots) and measures,
for each slot count and both prefix modes:

* aggregate tokens per second (total decoded tokens / batch wall time),
* p95 time to first token (streaming first-delta latency),
* prefix-cache hit rate (``timings.cache_n / usage.prompt_tokens``),
* peak GPU temperature and power (sampled with ``nvidia-smi`` while each
  batch runs; absent when no NVIDIA GPU is reachable).

The two modes use the SAME set of prompts. In *shared* mode every agent
carries one common conversation prefix that the engine caches once; in
*unshared* mode each request is forced to prefill the whole prompt
(``cache_prompt: false``), so the prefix is held per-slot. Because the
prompts are identical between modes and decoding is greedy
(``temperature: 0``), every agent must decode exactly the same tokens in
both modes; the receipt records that parity gate.

Usage::

    python3 tools/bench_concurrent_agents.py --url http://127.0.0.1:18092 \
        --output receipts/concurrent-prefix-agents.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as _dt
import json
import platform
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SCHEMA = "neuralsplice/bench-concurrent-agents/v1"
DEFAULT_SLOT_COUNTS = (1, 4, 8, 16)
MODES = ("shared", "unshared")

# A deterministic prefix bank keeps the shared prefix (and, separated by slot
# index, the unshared tails) reproducible run to run. The prefix is never
# tokenized here: the engine reports the authoritative token counts.
_PREFIX_SENTENCES = (
    "The primary agent context describes the model's role and constraints.",
    "Every agent under this conversation shares the same standing instructions.",
    "Answer tersely, prefer facts, and do not restate the question.",
    "Long-running assistants keep a stable system context across turns.",
    "The context block is repeated so it is large enough to amortize a prefill.",
    "Determinism matters: greedy decoding must not change with cache state.",
)
_PREFIX_TOKENS_PER_SENTENCE = 18
_TAIL_BANK = (
    "Summarize the protocol in one sentence.",
    "Name the first three prime numbers greater than ten.",
    "What is the sum of seven and nine?",
    "Give a one-word antonym for the word 'concise'.",
    "List two properties of a good cache eviction policy.",
    "Which is larger: two thirds or three fifths?",
    "State the difference between a hit and a miss.",
    "Rephrase 'verify before you trust' in four words.",
    "How many agents share a prefix in run {i}?",
    "Finish the sentence: a shared prefix saves ...",
    "What does p95 time to first token measure?",
    "Give the first line of a receipt for slot count {i}.",
    "Say 'cached' if a token came from the prefix cache.",
    "What is the square of the slot count {i}?",
    "Define aggregate throughput in one clause.",
    "Why must greedy outputs match across cache modes?",
)


def argparse_slots(value: str) -> tuple[int, ...]:
    try:
        slots = tuple(int(part) for part in value.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a comma list of ints: {value!r}")
    if not slots or any(s < 1 for s in slots):
        raise argparse.ArgumentTypeError(f"slot counts must be positive: {value!r}")
    return slots


def prefix_repeats(prefix_tokens: int) -> int:
    per_block = len(_PREFIX_SENTENCES) * _PREFIX_TOKENS_PER_SENTENCE
    return max(1, int(round(prefix_tokens / per_block)))


def build_prompt_text(repeats: int, tail_index: int) -> str:
    """The shared prefix followed by a distinct per-agent tail."""
    prefix = "\n".join(_PREFIX_SENTENCES * repeats)
    tail = _TAIL_BANK[tail_index % len(_TAIL_BANK)].format(i=tail_index)
    return f"{prefix}\nAgent {tail_index}: {tail}\n"


class GpuSampler:
    """Samples ``nvidia-smi`` temperature/power while a batch runs; records peaks."""

    def __init__(self, device: int = 0) -> None:
        self.device = device
        self.command = shutil.which("nvidia-smi")
        self.peak_temperature_c: float | None = None
        self.peak_power_w: float | None = None

    @property
    def available(self) -> bool:
        return self.command is not None

    def _sample(self) -> None:
        if not self.command:
            return
        try:
            out = subprocess.run(
                [self.command,
                 f"--id={self.device}",
                 "--query-gpu=temperature.gpu,power.draw",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            line = (out.stdout or "").strip().splitlines()
            if not line:
                return
            fields = [field.strip() for field in line[0].split(",")]
            if len(fields) < 2 or not fields[0]:
                return
            try:
                temp = float(fields[0])
            except ValueError:
                return
            self.peak_temperature_c = max(self.peak_temperature_c or temp, temp)
            if fields[1] and fields[1] not in ("N/A", "[N/A]"):
                try:
                    power = float(fields[1])
                except ValueError:
                    power = None
                if power is not None:
                    self.peak_power_w = max(self.peak_power_w or power, power)
        except (OSError, subprocess.SubprocessError):
            pass

    def sample_loop(self, stop: threading.Event) -> None:
        while not stop.is_set():
            self._sample()
            stop.wait(0.25)
        self._sample()

    def summary(self) -> dict[str, Any]:
        if not self.available:
            return {
                "available": False,
                "sampler": "nvidia-smi",
                "reason": "nvidia-smi not on PATH; no GPU temperature/power recorded",
                "peak_temperature_c": None,
                "peak_power_w": None,
            }
        if self.peak_temperature_c is None:
            return {
                "available": True,
                "sampler": "nvidia-smi",
                "reason": "nvidia-smi produced no reading",
                "peak_temperature_c": None,
                "peak_power_w": None,
            }
        return {
            "available": True,
            "sampler": "nvidia-smi",
            "reason": None,
            "peak_temperature_c": self.peak_temperature_c,
            "peak_power_w": self.peak_power_w,
        }


class RequestResult:
    def __init__(self) -> None:
        self.text = ""
        self.ttft_ms: float | None = None
        self.completion_tokens: int | None = None
        self.prompt_tokens: int | None = None
        self.cache_tokens: int | None = None
        self.error: str | None = None


def _read_sse(resp, result: RequestResult, t0: float) -> None:
    for raw in resp:
        for line in raw.decode("utf-8", errors="replace").splitlines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                return
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            choices = chunk.get("choices") or []
            if not choices:
                continue
            text = choices[0].get("text") or ""
            if text and result.ttft_ms is None:
                result.ttft_ms = (time.monotonic() - t0) * 1000.0
            result.text += text
            usage = chunk.get("usage") or {}
            timings = chunk.get("timings") or {}
            if usage.get("completion_tokens") is not None:
                result.completion_tokens = usage["completion_tokens"]
            if usage.get("prompt_tokens") is not None:
                result.prompt_tokens = usage["prompt_tokens"]
            detail = usage.get("prompt_tokens_details") or {}
            if detail.get("cached_tokens") is not None:
                result.cache_tokens = detail["cached_tokens"]
            if isinstance(timings.get("cache_n"), (int, float)):
                result.cache_tokens = timings["cache_n"]


def complete(base_url: str, model: str | None, prompt: str, max_tokens: int,
             cache_prompt: bool, timeout: float) -> RequestResult:
    result = RequestResult()
    body: dict[str, Any] = {
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "cache_prompt": cache_prompt,
    }
    if model:
        body["model"] = model
    t0 = time.monotonic()
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            _read_sse(resp, result, t0)
    except (urllib.error.HTTPError, urllib.error.URLError, OSError) as exc:
        result.error = str(exc)
    if result.completion_tokens is None and result.text:
        result.completion_tokens = len(result.text.split())
    return result


def run_batch(base_url: str, model: str | None, prompts: tuple[str, ...],
              max_tokens: int, cache_prompt: bool, timeout: float,
              gpu: GpuSampler) -> tuple[list[RequestResult], float]:
    """Submit ``prompts`` concurrently; sample GPU peaks over the same window."""
    stop = threading.Event()
    if gpu.available:
        sampler = threading.Thread(target=gpu.sample_loop, args=(stop,), daemon=True)
        sampler.start()
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        futures = [pool.submit(complete, base_url, model, p, max_tokens, cache_prompt, timeout)
                   for p in prompts]
        results = [future.result() for future in futures]
    wall = time.monotonic() - t0
    if gpu.available:
        stop.set()
        sampler.join(timeout=5)
    return results, wall


def summarize(results: list[RequestResult], wall: float) -> dict[str, Any]:
    decoded = sum(r.completion_tokens or 0 for r in results)
    prompt = sum(r.prompt_tokens or 0 for r in results)
    cached = sum(r.cache_tokens or 0 for r in results)
    ttfts = sorted(r.ttft_ms for r in results if r.ttft_ms is not None and not r.error)
    p95 = ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.95))] if ttfts else None
    return {
        "aggregate_tokens_per_s": round(decoded / wall, 4) if wall > 0 else None,
        "p95_ttft_ms": round(p95, 2) if p95 is not None else None,
        "prefix_cache_hit_rate": round(cached / prompt, 6) if prompt else 0.0,
        "decoded_tokens": decoded,
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "wall_s": round(wall, 4),
        "request_count": len(results),
        "errors": [r.error for r in results if r.error],
    }


def validate_receipt(receipt: dict[str, Any],
                     slot_counts: tuple[int, ...] = DEFAULT_SLOT_COUNTS) -> list[str]:
    """Reject a receipt missing a slot count or showing zero shared-mode hits.

    This is the negative-control gate required by the goal:

    * every slot count must have a measured cell for both prefix modes, and
    * a shared-mode cell must not record a zero prefix-cache hit rate
      (a shared prefix that claimed caching but never hit is a failed run).
    """
    problems: list[str] = []
    cells = receipt.get("cells") or {}
    for slots in slot_counts:
        for mode in MODES:
            cell = cells.get(f"{slots}:{mode}")
            if not isinstance(cell, dict):
                problems.append(f"missing cell for slot count {slots} in {mode} mode")
                continue
            if cell.get("slot_count") != slots:
                problems.append(f"cell {slots}:{mode} slot_count is {cell.get('slot_count')!r}")
            if cell.get("mode") != mode:
                problems.append(f"cell {slots}:{mode} mode is {cell.get('mode')!r}")
            for metric in ("aggregate_tokens_per_s", "p95_ttft_ms", "prefix_cache_hit_rate"):
                if cell.get(metric) is None:
                    problems.append(f"cell {slots}:{mode} missing {metric}")
    for slots in slot_counts:
        cell = cells.get(f"{slots}:shared")
        if isinstance(cell, dict):
            rate = cell.get("prefix_cache_hit_rate")
            if isinstance(rate, (int, float)) and rate <= 0:
                problems.append(f"cell {slots}:shared hit rate is zero ({rate})")
    if receipt.get("greedy_parity", {}).get("identical") is False:
        problems.append("greedy outputs are not token-identical between modes")
    return problems


def _tail_label(prompt: str) -> str:
    lines = [line for line in prompt.split("\n") if line]
    return lines[-1] if lines else ""


def _parity(prompts_by_cell: dict[tuple[int, str], tuple[str, ...]],
            cells: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compare, slot count by slot count, each prompt's shared vs unshared text.

    The two arms submit the SAME prompt list; only ``cache_prompt`` differs.
    Greedy decoding must therefore produce the same tokens in both arms, so
    each agent's decoded text has to match element for element per slot count.
    """
    per_cell: list[dict[str, Any]] = []
    identical = True
    for slots in sorted({s for s, _ in prompts_by_cell}):
        prompts = prompts_by_cell[(slots, "shared")]
        shared_out = (cells.get(f"{slots}:shared") or {}).get("outputs") or [None] * len(prompts)
        unshared_out = (cells.get(f"{slots}:unshared") or {}).get("outputs") or [None] * len(prompts)
        for i, (prompt, s_out, u_out) in enumerate(zip(prompts, shared_out, unshared_out)):
            match = s_out is not None and s_out == u_out
            identical = identical and match
        per_cell.append({
            "slot_count": slots,
            "agents": [(i, _tail_label(p)) for i, p in enumerate(prompts)],
            "shared": shared_out,
            "unshared": unshared_out,
            "identical": shared_out == unshared_out,
        })
    return {"identical": identical, "per_cell": per_cell}


def run(args: argparse.Namespace) -> int:
    url = args.url.rstrip("/")
    repeats = prefix_repeats(args.prefix_tokens)
    # Build each agent's prompt once; shared vs unshared reuse the SAME text
    # and differ only in whether the prefix is cached.
    prompts_by_cell: dict[tuple[int, str], tuple[str, ...]] = {}
    for slots in args.slots:
        for mode in MODES:
            prompts_by_cell[(slots, mode)] = tuple(
                build_prompt_text(repeats, i) for i in range(slots))

    cells: dict[str, dict[str, Any]] = {}
    gpu = GpuSampler()
    for slots in args.slots:
        # Prime the shared prefix once per slot so the shared arm is the
        # steady-state reuse of a warm conversation; the unshared arm is cold.
        if args.warmup:
            warm_text = build_prompt_text(repeats, 0)
            for _ in range(args.warmup):
                complete(url, args.model, warm_text, 2, True, args.timeout)
        for mode in MODES:
            prompts = prompts_by_cell[(slots, mode)]
            results, wall = run_batch(
                url, args.model, prompts, args.max_tokens,
                mode == "shared", args.timeout, gpu)
            summary = summarize(results, wall)
            summary.update({
                "slot_count": slots,
                "mode": mode,
                "peak_gpu_temperature_c": gpu.peak_temperature_c,
                "peak_gpu_power_w": gpu.peak_power_w,
                "outputs": [r.text for r in results],
            })
            cells[f"{slots}:{mode}"] = summary
            print(f"{slots:>2}/{mode:<8} tok/s={summary['aggregate_tokens_per_s']} "
                  f"p95_ttft={summary['p95_ttft_ms']}ms "
                  f"hit={summary['prefix_cache_hit_rate']:.3f} "
                  f"gpu={summary['peak_gpu_temperature_c']}C/{summary['peak_gpu_power_w']}W")

    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "bench": "concurrent agents: shared prefix vs unshared prefixes",
        "engine": {"url": url, "model": args.model},
        "config": {
            "slot_counts": list(args.slots),
            "modes": list(MODES),
            "temperature": 0,
            "max_tokens": args.max_tokens,
            "prefix_tokens": args.prefix_tokens,
            "prefix_repeats": repeats,
            "warmup": args.warmup,
        },
        "gpu": gpu.summary(),
        "cells": cells,
        "greedy_parity": _parity(prompts_by_cell, cells),
        "host": f"{platform.node()} ({platform.machine()}, {sys.platform})",
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
    }
    problems = validate_receipt(receipt, args.slots)
    receipt["gate"] = {
        "all_cells_present": not any("missing cell" in p for p in problems),
        "shared_hit_rate_positive": not any("hit rate is zero" in p for p in problems),
        "greedy_parity": receipt["greedy_parity"]["identical"],
        "problems": problems,
    }
    receipt["verdict"] = "pass" if not problems and receipt["greedy_parity"]["identical"] else "fail"
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out}")
    else:
        print(json.dumps(receipt, indent=2))
    return 0 if receipt["verdict"] == "pass" else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:18092",
                    help="OpenAI-compatible /v1/completions base URL")
    ap.add_argument("--model", help="model id to send (default: engine's loaded model)")
    ap.add_argument("--slots", type=argparse_slots, default="1,4,8,16",
                    help="comma list of concurrent agent counts")
    ap.add_argument("--prefix-tokens", type=int, default=256,
                    help="target length of the shared prefix, in tokens (approximate)")
    ap.add_argument("--max-tokens", type=int, default=32, help="tokens to decode per agent")
    ap.add_argument("--warmup", type=int, default=1,
                    help="prime the shared prefix once per slot (0=off)")
    ap.add_argument("--timeout", type=float, default=600.0, help="per-request HTTP timeout")
    ap.add_argument("--output", type=Path, help="write the receipt here (default: stdout)")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())