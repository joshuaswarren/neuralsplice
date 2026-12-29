#!/usr/bin/env python3
"""Relay decode on two devices against each device alone: the speed gap and token parity.

The relay arm is the composer's own slot handoff: one llama-server prefills, its KV slot file crosses the slot relay
(or a shared directory), and another llama-server decodes from it. The single arms run the same prompt on one server.
All three go through `hccomposer.router.Router`, so a relay run whose decode server recomputed the prompt is an error.

Start both servers first, with `--slots --slot-save-path DIR -lv 4 > LOG 2>&1`, from builds that share one
LLAMA_STATE_SEQ_VERSION. Run this on the decode server's host:

  tools/relay_decode_bench.py --prefill b60=http://127.0.0.1:18081 --decode apple=http://127.0.0.1:18082 \\
      --slot-dir /dev/shm/decode-slots --relay http://127.0.0.1:18091 --model qwen3-0.6b \\
      --device "b60=gpu:Arc Pro B60" --server-log b60=b60.log \\
      --device "apple=gpu:Apple M1" --server-log apple=apple.log --out result.json

  tools/relay_decode_bench.py --render result.json     # the Markdown that CI puts in the job summary

`speedup` is the faster single device's median time over the relay's, per prompt length. `gap_percent` is
(1 - speedup) * 100: positive means the relay is slower than one device, 0 is break-even. `no_transfer_speedup` is
the speedup if export, transfer, import and erase cost nothing. `decode_throughput` judges the decode stage itself:
the relay's decode tok/s against the decode device alone (the single-GPU baseline for relay decode), 5% being the
bar. Token parity compares the relay with the decode device alone, by token ID. A result counts as a multi-GPU gap
only when both devices are `gpu`, and a `gpu` device needs its server's startup log: llama-server only warns when it
finds no GPU, then runs on the CPU.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import re
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
SCHEMA = "neuralsplice/relay-decode-bench/v1"
STAGES = ("prefill_s", "export_s", "transfer_s", "import_s", "decode_s", "erase_s")
WORDS = ("amber", "basin", "cedar", "delta", "ember", "fjord", "grove", "harbor", "inlet", "jasper", "kelp", "lagoon",
         "meadow", "nectar", "orchard", "prairie", "quarry", "ridge", "saffron", "tundra", "umber", "valley", "willow")

Complete = Callable[[Mapping[str, Any]], Mapping[str, Any]]


def make_prompt(records: int, seed: int) -> str:
    """Records that do not repeat, so no two prompts share more than their first line."""
    rng = random.Random(seed)
    lines = [f"Inventory log {seed}. Read every record, then answer."]
    lines += [f"Record {i}: {rng.choice(WORDS)} {rng.choice(WORDS)} holds {rng.randrange(1000)} crates."
              for i in range(records)]
    return "\n".join([*lines, "Question: describe the inventory and name its largest holdings.\nAnswer:"])


def first_difference(a: Sequence[int], b: Sequence[int]) -> int | None:
    """The first index where two token lists differ, or None when they are equal."""
    if list(a) == list(b):
        return None
    return next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))


def run_once(complete: Complete, label: str, prompt: str, max_tokens: int) -> dict[str, Any]:
    reply = complete({"model": label, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "seed": 0,
                      "cache_prompt": False, "return_tokens": True, "ignore_eos": True})
    composer, timings, tokens = reply["composer"], reply.get("timings") or {}, reply.get("token_ids")
    if composer["mode"] != label:
        raise ValueError(f"asked for {label}, but {composer['mode']} answered")
    if not isinstance(tokens, list) or len(tokens) != max_tokens:
        raise ValueError(f"{label} returned {len(tokens) if isinstance(tokens, list) else 'no'} token IDs, "
                         f"not {max_tokens}")
    if not label.startswith("xkv:") and timings.get("cache_n") != 0:
        raise ValueError(f"{label} reports cache_n={timings.get('cache_n')}; a single arm must prefill it all")
    return {"arm": label, "elapsed_s": composer["elapsed_s"], "prompt_tokens": composer["prompt_tokens"],
            "stages": composer["stages"], "decode_tok_s": timings.get("predicted_per_second"), "token_ids": tokens}


def gpu_evidence(log: str) -> str:
    """The lines of a llama-server startup log that show every layer on a GPU, or ValueError."""
    offloads = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log)
    if "no usable GPU found" in log or "llvmpipe" in log or not offloads:
        raise ValueError("the server log does not show a GPU (start llama-server with -lv 4)")
    if any(done != total for done, total in offloads):
        raise ValueError(f"only {offloads[0][0]} of {offloads[0][1]} layers are on the GPU")
    devices = dict.fromkeys(re.findall(r"using device (\S+ \([^)]*\)+)", log))
    return "; ".join([*devices, f"offloaded {offloads[0][0]}/{offloads[0][1]} layers"])


def measure(complete: Complete, singles: tuple[str, str], relay: str, records: Sequence[int], *, prompts: int,
            max_tokens: int, rounds: int, log: Callable[[str], None] = lambda _: None) -> list[dict[str, Any]]:
    """Every prompt runs `rounds` times in the order A B R R B A, after one discarded run of each arm."""
    prefill, decode = singles
    for label in (prefill, decode, relay):
        run_once(complete, label, make_prompt(records[0], 0), max_tokens)
    runs = []
    for size in records:
        for index in range(prompts):
            prompt = make_prompt(size, 1000 * size + index + 1)
            for turn in range(rounds):
                for label in (prefill, decode, relay, relay, decode, prefill):
                    run = {"records": size, "prompt": index, "round": turn,
                           **run_once(complete, label, prompt, max_tokens)}
                    runs.append(run)
                    log(f"{run['prompt_tokens']} tokens, prompt {index}: {label} {run['elapsed_s']:.3f} s")
    return runs


def _move_s(stages: Mapping[str, float]) -> float:
    """Time spent moving KV state. Only `transfer_s` may be absent: servers that share a directory copy nothing."""
    return stages["export_s"] + stages.get("transfer_s", 0.0) + stages["import_s"] + stages["erase_s"]


def _decode_throughput(by_arm: Mapping[str, Sequence[Mapping[str, Any]]], decode: str, relay: str) -> dict[str, Any] | None:
    """The decode stage's own throughput: the relay against the decode device alone, or None without server rates."""
    def rate(arm: str) -> float | None:
        rates = [r["decode_tok_s"] for r in by_arm[arm] if r["decode_tok_s"]]
        return statistics.median(rates) if rates else None

    device, relayed = rate(decode), rate(relay)
    if not (device and relayed):
        return None
    return {"decode_device_tok_s": device, "relay_tok_s": relayed, "ratio": relayed / device,
            "gap_percent": (1 - relayed / device) * 100}


def _parity(runs: Sequence[Mapping[str, Any]], decode: str, relay: str) -> dict[str, Any]:
    exact, unstable, differs = 0, [], []
    prompts = sorted({run["prompt"] for run in runs})
    for prompt in prompts:
        reference, *repeats = [r["token_ids"] for r in runs if r["prompt"] == prompt and r["arm"] == decode]
        relayed = [r["token_ids"] for r in runs if r["prompt"] == prompt and r["arm"] == relay]
        if any(first_difference(reference, tokens) is not None for tokens in repeats):
            unstable.append(prompt)
        at = [i for i in (first_difference(reference, tokens) for tokens in relayed) if i is not None]
        if at:
            differs.append({"prompt": prompt, "first_difference": min(at)})
        elif prompt not in unstable:
            exact += 1
    return {"prompts": len(prompts), "exact": exact, "differs": differs, "reference_unstable": unstable}


def summarize(runs: Sequence[Mapping[str, Any]], singles: tuple[str, str], relay: str) -> list[dict[str, Any]]:
    cells = []
    for size in sorted({run["records"] for run in runs}):
        cell = [run for run in runs if run["records"] == size]
        by_arm = {label: [r for r in cell if r["arm"] == label] for label in (*singles, relay)}
        median = {label: statistics.median(r["elapsed_s"] for r in rows) for label, rows in by_arm.items()}
        best = min(singles, key=median.__getitem__)
        stages = {name: statistics.median(r["stages"][name] for r in by_arm[relay])
                  for name in STAGES if name in by_arm[relay][0]["stages"]}
        move = statistics.median(_move_s(r["stages"]) for r in by_arm[relay])
        unmoved = statistics.median(r["elapsed_s"] - _move_s(r["stages"]) for r in by_arm[relay])
        speedup = median[best] / median[relay]
        cells.append({
            "prompt_tokens": round(statistics.median(r["prompt_tokens"] for r in cell)),
            "runs_per_arm": len(by_arm[relay]),
            "median_s": median,
            "range_s": {label: [min(r["elapsed_s"] for r in rows), max(r["elapsed_s"] for r in rows)]
                        for label, rows in by_arm.items()},
            "best_single": best,
            "speedup": speedup,
            "gap_percent": (1 - speedup) * 100,
            "speedup_by_single": {label: median[label] / median[relay] for label in singles},
            "relay_stages_s": stages,
            "move_s": move,
            "no_transfer_speedup": median[best] / unmoved,
            "kv_bytes": max(r["stages"].get("kv_bytes") or 0 for r in by_arm[relay]),
            "decode_throughput": _decode_throughput(by_arm, singles[1], relay),
            "parity": _parity(cell, singles[1], relay),
        })
    return cells


def verdict(cells: Sequence[Mapping[str, Any]], devices: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    speedup = math.exp(statistics.fmean(math.log(cell["speedup"]) for cell in cells))
    rates = [cell["decode_throughput"] for cell in cells if cell.get("decode_throughput")]
    return {
        "multi_gpu": all(device["kind"] == "gpu" for device in devices),
        "speedup": speedup,
        "gap_percent": (1 - speedup) * 100,
        "decode_gap_percent": (1 - math.exp(statistics.fmean(math.log(r["ratio"]) for r in rates))) * 100
        if rates else None,
        "decode_within_5pct": all(abs(r["gap_percent"]) <= 5.0 for r in rates) if rates else None,
        "parity_exact": sum(cell["parity"]["exact"] for cell in cells),
        "parity_prompts": sum(cell["parity"]["prompts"] for cell in cells),
    }


def render(result: Mapping[str, Any]) -> str:
    total, devices = result["summary"], result["devices"]
    where = " -> ".join(f"{d['name']} ({d['description']})" for d in devices)
    cells = result["cells"]
    if total.get("decode_gap_percent") is None and result.get("runs"):
        # Receipts saved before the decode-throughput metric: rebuild the summary from their runs.
        cells = summarize(result["runs"], (*result["arms"]["singles"],), result["arms"]["relay"])
        total = verdict(cells, devices)
    if total["multi_gpu"]:
        head = (f"**Multi-GPU gap: {total['gap_percent']:+.1f}%.** Relay decode ran at {total['speedup']:.3f}x the "
                "speed of the best single GPU (geometric mean over prompt lengths; positive is behind).")
    else:
        head = ("**Not a GPU gap:** at least one device is not a GPU. This run checks the path; its relay ran at "
                f"{total['speedup']:.3f}x the speed of the best single device.")
    lines = [f"### Relay decode: {where}", "", head]
    if total.get("decode_gap_percent") is not None:
        worst = max((abs(c["decode_throughput"]["gap_percent"]), c["decode_throughput"]["gap_percent"])
                    for c in cells if c.get("decode_throughput"))
        bar = "within" if total["decode_within_5pct"] else "OUTSIDE"
        lines.append(
            f"**Relay decode throughput: {1 - total['decode_gap_percent'] / 100:.3f}x the decode device alone "
            f"(geometric mean over prompt lengths; worst prompt size {worst[1]:+.1f}%; {bar} the 5% bar).**")
    lines += ["",
              (f"Token parity with the decode device: {total['parity_exact']} of {total['parity_prompts']} prompts "
               f"exact. Model `{result['model']}`, {result['max_tokens']} output tokens, commit "
               f"`{result['commit'][:12]}`, {result['created_at']}."), "",
             "| Prompt tokens | " + " | ".join(f"{d['name']} alone" for d in devices) +
             " | Relay | Speedup | Gap | KV moved | Move time | Speedup if the move were free | Parity |",
             "|" + "---:|" * (len(devices) + 8)]
    for cell in result["cells"]:
        singles = " | ".join(f"{cell['median_s'][label]:.3f} s" for label in result["arms"]["singles"])
        lines.append(
            f"| {cell['prompt_tokens']} | {singles} | {cell['median_s'][result['arms']['relay']]:.3f} s "
            f"| {cell['speedup']:.3f}x | {cell['gap_percent']:+.1f}% | {cell['kv_bytes'] / 2**20:.1f} MiB "
            f"| {cell['move_s']:.3f} s | {cell['no_transfer_speedup']:.3f}x "
            f"| {cell['parity']['exact']}/{cell['parity']['prompts']} |")
    return "\n".join(lines) + "\n"


def make_router(args: argparse.Namespace, directory: Path) -> tuple[Any, tuple[str, str], str]:
    """A router over the two servers. Every request names its mode, so the plan's costs never choose anything."""
    sys.path.insert(0, str(REPO / "composer" / "src"))
    from hccomposer.router import load_router

    (prefill, prefill_url), (decode, decode_url) = args.prefill, args.decode
    cost = {"prefill_s": [0, 0, 0], "decode_s": [0, 0]}
    (directory / "plan.json").write_text(json.dumps({
        "model": {"n_layers": 1, "n_heads": 1, "n_kv_heads": 1, "head_dim": 1, "kv_bytes_per_elem": 2},
        "engines": {prefill: cost, decode: cost},
        "links": {"relay": {"rtt_s": 0, "Bps": 1e9}},
        "modes": [{"type": "single", "engine": prefill}, {"type": "single", "engine": decode},
                  {"type": "xkv", "prefill": prefill, "decode": decode, "link": "relay", "layer_pipelined": False,
                   "handoff_s": 0}]}))
    source = {"relay": args.relay} if args.relay else {"slot_dir": str(args.slot_dir)}
    (directory / "route.json").write_text(json.dumps({
        "plan": "plan.json", "ledger": "ledger",
        "engines": {prefill: {"url": prefill_url, "model": args.model, **source},
                    decode: {"url": decode_url, "model": args.model, "slot_dir": str(args.slot_dir)}}}))
    router = load_router(directory / "route.json")
    relay = next(label for label in router.modes if label.startswith("xkv:"))
    return router, (f"single:{prefill}", f"single:{decode}"), relay


def _named_url(text: str) -> tuple[str, str]:
    name, sep, url = text.partition("=")
    if not (name and sep and url.startswith(("http://", "https://"))):
        raise argparse.ArgumentTypeError(f"{text!r} is not NAME=URL")
    return name, url.rstrip("/")


def _named_path(text: str) -> tuple[str, Path]:
    name, sep, path = text.partition("=")
    if not (name and sep and path):
        raise argparse.ArgumentTypeError(f"{text!r} is not NAME=FILE")
    return name, Path(path)


def _device(text: str) -> tuple[str, str, str]:
    name, _, rest = text.partition("=")
    kind, _, description = rest.partition(":")
    if not name or kind not in ("gpu", "cpu") or not description:
        raise argparse.ArgumentTypeError(f"{text!r} is not NAME=gpu:DESCRIPTION or NAME=cpu:DESCRIPTION")
    return name, kind, description


def _commit() -> str:
    done = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return done.stdout.strip() or "unknown"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--render", type=Path, metavar="RESULT", help="print a saved result as Markdown and exit")
    parser.add_argument("--prefill", type=_named_url, metavar="NAME=URL")
    parser.add_argument("--decode", type=_named_url, metavar="NAME=URL")
    parser.add_argument("--device", type=_device, action="append", default=[], metavar="NAME=KIND:DESCRIPTION")
    parser.add_argument("--server-log", type=_named_path, action="append", default=[], metavar="NAME=FILE",
                        help="startup log of a server whose --device is gpu")
    parser.add_argument("--slot-dir", type=Path, help="the decode server's --slot-save-path")
    parser.add_argument("--relay", help="slot relay of the prefill server; without it both servers save to --slot-dir")
    parser.add_argument("--model", help="the model ID both servers answer to")
    parser.add_argument("--records", default="16,64,192", help="prompt sizes in records of about 15 tokens")
    parser.add_argument("--prompts", type=int, default=3, help="prompts per size")
    parser.add_argument("--rounds", type=int, default=1, help="A B R R B A passes per prompt")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--commit", help="the commit under test, when this is not a git checkout")
    parser.add_argument("--note", action="append", default=[], help="a condition to record in the result")
    parser.add_argument("--require-parity", action="store_true", help="exit 1 when any relay token differs")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.render:
        print(render(json.loads(args.render.read_text(encoding="utf-8"))), end="")
        return 0
    if missing := [flag for flag in ("prefill", "decode", "slot_dir", "model", "out") if getattr(args, flag) is None]:
        parser.error("missing " + ", ".join("--" + flag.replace("_", "-") for flag in missing))
    declared = {name: {"name": name, "kind": kind, "description": text} for name, kind, text in args.device}
    names = (args.prefill[0], args.decode[0])
    if names[0] == names[1] or set(declared) != set(names):
        parser.error("give the two servers different names and each one a --device")
    logs = dict(args.server_log)
    for name, device in declared.items():
        if device["kind"] == "gpu":
            if name not in logs:
                parser.error(f"{name} is a gpu device, so it needs --server-log {name}=FILE")
            try:
                device["evidence"] = gpu_evidence(logs[name].read_text(encoding="utf-8", errors="replace"))
            except ValueError as error:
                parser.error(f"{name}: {error}")
    records = [int(size) for size in args.records.split(",")]
    if min(*records, args.prompts, args.rounds, args.max_tokens, 1) < 1:
        parser.error("--records, --prompts, --rounds and --max-tokens must be positive")

    with tempfile.TemporaryDirectory() as directory:
        router, singles, relay = make_router(args, Path(directory))
        runs = measure(router.complete, singles, relay, records, prompts=args.prompts, max_tokens=args.max_tokens,
                       rounds=args.rounds, log=lambda line: print(line, file=sys.stderr, flush=True))
    cells, devices = summarize(runs, singles, relay), [declared[name] for name in names]
    result = {"schema": SCHEMA, "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
              "commit": args.commit or _commit(), "router_host": f"{platform.system()} {platform.machine()}",
              "model": args.model, "max_tokens": args.max_tokens, "devices": devices, "notes": args.note,
              "arms": {"singles": list(singles), "relay": relay}, "summary": verdict(cells, devices),
              "cells": cells, "runs": runs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(render(result), end="")
    exact = result["summary"]["parity_exact"] == result["summary"]["parity_prompts"]
    return 1 if args.require_parity and not exact else 0


if __name__ == "__main__":
    sys.exit(main())
