#!/usr/bin/env python3
"""A DSpark drafter against plain decode: acceptance length, token parity and decode speed on one machine.

Every leg starts one llama-server, sends each prompt once (greedy, no prompt cache) and stops it. The legs run forwards
and then backwards, so a machine that slows down over time slows every arm.

  tools/dspark_bench.py --server llama-server --model TARGET.gguf --draft DSPARK.gguf --n-max 2,4,7,block --out r.json

Acceptance length is the number of tokens per verification round with the target's own token in it, the figure that
DSpark model cards report. It hardly depends on the machine; the speed does. An answer that differs from plain decode
is listed with the first token that differs and how close the target's two best tokens were there: verifying a block in
one pass rounds differently from single-token passes, and that can flip a near tie. Anything else is a defect.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "layer-splice"))
from layersplice import dspark
from layersplice.auto_router import read_gguf_meta

PROMPTS = {
    "code-1": "Write a Python function that merges two sorted lists into one sorted list. Include a docstring.",
    "code-2": "Write a C function that reverses a singly linked list in place, and explain its running time.",
    "code-3": "Write a SQL query that returns the three best-paid employees of every department.",
    "math-1": "A train travels 180 km in 2.5 hours, then 90 km in 1 hour. What is its average speed? Show each step.",
    "math-2": "Solve 3x^2 - 12x + 9 = 0 and check both solutions.",
    "math-3": "How many positive integers below 100 are divisible by 3 or 5? Explain the counting.",
    "edit-1": "Correct the grammar and return only the text: She dont know where is the keys, and neither do him.",
    "edit-2": "Rewrite as a bulleted list: The kit contains a tent, two sleeping bags, a stove, a lamp and a first-aid box.",
    "edit-3": "Turn this into JSON with the keys name, city and age: Maria is 34 years old and lives in Lisbon.",
    "chat-1": "Explain to a ten-year-old why the sky is blue.",
    "chat-2": "Give me a short packing list for a rainy weekend in the mountains.",
    "chat-3": "Describe a quiet harbour at sunrise in one paragraph.",
}


def first_difference(a: list[int], b: list[int]) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def summarize(rows: list[dict]) -> dict:
    """Per arm: speed, acceptance and parity with the first plain leg. The first token of an answer comes from the
    prompt; every later one belongs to a round, which gives its accepted draft tokens and one of the target."""
    reference = {}
    for r in rows:
        if r["arm"] == "plain":
            reference.setdefault(r["prompt"], r["ids"])
    out = {}
    for arm in dict.fromkeys(r["arm"] for r in rows):
        mine = [r for r in rows if r["arm"] == arm]
        by_rounds = sum(r["n"] - 1 for r in mine)
        accepted, drafted = sum(r["accepted"] for r in mine), sum(r["drafted"] for r in mine)
        differs = [{"prompt": r["prompt"], "leg": r["leg"], "at": first_difference(r["ids"], reference[r["prompt"]])}
                   for r in mine if r["ids"] != reference[r["prompt"]]]
        out[arm] = {
            "tokens_per_second": round(1000 * sum(r["n"] for r in mine) / sum(r["ms"] for r in mine), 2),
            "acceptance_length": round(by_rounds / (by_rounds - accepted), 3),
            "acceptance_rate": round(accepted / drafted, 3) if drafted else None,
            "answers": len(mine), "same_tokens": len(mine) - len(differs), "differs": differs,
        }
    for arm in out.values():
        arm["speedup"] = round(arm["tokens_per_second"] / out["plain"]["tokens_per_second"], 3)
    return out


def post(base: str, path: str, body: dict) -> dict:
    request = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as r:
        return json.loads(r.read())


@contextmanager
def server(args, log: Path, n_max: int = 0):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    command = [args.server, "--model", args.model, "--host", "127.0.0.1", "--port", str(port), "--ctx-size", "4096",
               "--parallel", "1", "--n-gpu-layers", str(args.n_gpu_layers), "--threads", str(args.threads), "--jinja"]
    if n_max:
        command += ["--model-draft", args.draft, "--spec-type", "draft-dspark", "--spec-draft-n-max", str(n_max),
                    "--spec-draft-n-min", "0", "--spec-draft-p-min", "0"]
    base = f"http://127.0.0.1:{port}"
    with log.open("wb") as out:
        proc = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT)
        try:
            for _ in range(1200):
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server ended with {proc.returncode}; see {log}")
                try:
                    with urllib.request.urlopen(base + "/health", timeout=5) as r:
                        if r.status == 200:
                            break
                except OSError:
                    time.sleep(0.25)
            else:
                raise RuntimeError(f"llama-server did not become ready; see {log}")
            yield base
        finally:
            proc.terminate()
            proc.wait(60)


def answer(base: str, ids: list[int], args) -> dict:
    r = post(base, "/completion", {"prompt": ids, "n_predict": args.predict, "temperature": 0, "top_k": 1, "seed": 0,
                                   "cache_prompt": False, "return_tokens": True})
    t = r["timings"]
    return {"ids": r["tokens"], "n": t["predicted_n"], "ms": t["predicted_ms"],
            "drafted": t.get("draft_n", 0), "accepted": t.get("draft_n_accepted", 0)}


def margin(base: str, ids: list[int]) -> float | None:
    """The gap in log-probability between the target's two best next tokens."""
    r = post(base, "/completion", {"prompt": ids, "n_predict": 1, "temperature": 0, "n_probs": 2, "cache_prompt": False})
    top = (r.get("completion_probabilities") or [{}])[0].get("top_logprobs") or []
    return round(top[0]["logprob"] - top[1]["logprob"], 4) if len(top) > 1 else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True, help="target GGUF")
    ap.add_argument("--draft", required=True, help="DSpark drafter GGUF")
    ap.add_argument("--n-max", default="block", help="draft lengths to compare, comma separated; 'block' is the drafter's own")
    ap.add_argument("--predict", type=int, default=96, help="tokens per answer")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--n-gpu-layers", type=int, default=99)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    target, draft = read_gguf_meta(args.model), read_gguf_meta(args.draft)
    block = dspark.draft_len(draft)
    lengths = sorted({min(block, block if n == "block" else int(n)) for n in args.n_max.split(",")})
    tapped, full = dspark.taps(draft), dspark.full_attention_layers(target)
    arms = [("plain", 0), *((f"n{n}", n) for n in lengths)]
    logs = args.out.parent
    logs.mkdir(parents=True, exist_ok=True)

    rows, prompts = [], {}
    for leg, (arm, n_max) in enumerate([*arms, *reversed(arms)]):
        with server(args, logs / f"{leg:02}-{arm}.log", n_max) as base:
            if not prompts:
                for name, text in PROMPTS.items():
                    chat = post(base, "/apply-template", {"messages": [{"role": "user", "content": text}]})["prompt"]
                    prompts[name] = post(base, "/tokenize", {"content": chat, "add_special": True})["tokens"]
            for name, ids in prompts.items():
                rows.append({"arm": arm, "leg": leg, "prompt": name, **answer(base, ids, args)})
        mine = [r for r in rows if r["leg"] == leg]
        print(f"leg {leg:2} {arm:6} {1000 * sum(r['n'] for r in mine) / sum(r['ms'] for r in mine):7.2f} tok/s  "
              f"accepted {sum(r['accepted'] for r in mine)}/{sum(r['drafted'] for r in mine)}", flush=True)

    result = summarize(rows)
    differs = {(d["prompt"], d["at"]): None for arm in result.values() for d in arm["differs"]}
    if differs:
        reference = {r["prompt"]: r["ids"] for r in rows if r["leg"] == 0}
        with server(args, logs / "margins.log") as base:
            for prompt, at in differs:
                differs[prompt, at] = margin(base, prompts[prompt] + reference[prompt][:at])
        for arm in result.values():
            for d in arm["differs"]:
                d["margin"] = differs[d["prompt"], d["at"]]
    version = subprocess.run([args.server, "--version"], capture_output=True, text=True, check=False)
    args.out.write_text(json.dumps({
        "model": Path(args.model).name, "draft": Path(args.draft).name,
        "server": (version.stdout + version.stderr).strip().splitlines()[:1],
        "machine": f"{platform.system()} {platform.machine()}, {args.threads} threads",
        "block": block, "taps": tapped, "full_attention_layers": full, "tap_layout": dspark.tap_layout(tapped, full),
        "predict": args.predict, "arms": result, "rows": rows}, indent=1) + "\n")

    print(f"\n{Path(args.draft).name}: block {block}, taps {tapped}, {dspark.tap_layout(tapped, full)}\n")
    print("| arm | tok/s | speedup | acceptance length | accepted | same tokens as plain |\n|---|---:|---:|---:|---:|---:|")
    for arm, r in result.items():
        rate = "" if r["acceptance_rate"] is None else f"{r['acceptance_rate']:.1%}"
        print(f"| {arm} | {r['tokens_per_second']} | {r['speedup']} | {r['acceptance_length']} | {rate} "
              f"| {r['same_tokens']}/{r['answers']} |")
    for arm, r in result.items():
        for d in r["differs"]:
            print(f"{arm} {d['prompt']}: differs at token {d['at']}, margin of the target there {d['margin']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
