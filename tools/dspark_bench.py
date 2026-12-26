#!/usr/bin/env python3
"""A DSpark drafter against plain decode: acceptance length, token parity and decode speed on one machine.

Two hosts run the drafter. llama-server verifies a draft in one pass and gives the speed. With --worker, the managed
worker of this repo then answers the same prompts. It must give the tokens of plain decode, so all its arms draft for
the same text, and it can draft a whole block and offer only the first K tokens of it.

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "layer-splice"))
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


def summarize_managed(rows: list[dict]) -> dict:
    """Per arm of the managed worker: acceptance, and which answers are not those of its plain arm."""
    plain = {r["prompt"]: r["ids"] for r in rows if r["arm"] == "plain"}
    out = {}
    for arm in dict.fromkeys(r["arm"] for r in rows if r["arm"] != "plain"):
        mine = [r for r in rows if r["arm"] == arm]
        rounds, offered, accepted = (sum(r[key] for r in mine) for key in ("rounds", "offered", "accepted"))
        out[arm] = {
            "acceptance_length": round(sum(len(r["ids"]) - 1 for r in mine) / rounds, 3),
            "acceptance_rate": round(accepted / offered, 3) if offered else None,
            "draft_ms_per_round": round(sum(r["draft_us"] for r in mine) / rounds / 1000, 2),
            "answers": len(mine), "differs": [r["prompt"] for r in mine if r["ids"] != plain[r["prompt"]]],
        }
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


def managed_rows(args, block: int, prompts: dict, reference: dict) -> list[dict]:
    """Every prompt through ls-worker-llamacpp: plain, then K offered tokens from a block cut to K and a whole one."""
    sys.path.insert(0, str(ROOT / "layer-splice/native"))
    from test_managed_live import Worker

    os.environ["LS_ECON_OFF"] = "1"  # keep drafting when it does not pay: this measures acceptance
    cfg = argparse.Namespace(target=args.model, binary=str(Path(args.worker).resolve()), n_ctx=4096,
                             n_gpu_layers=args.n_gpu_layers, worker=["--threads", str(args.threads)])
    pairs = dict.fromkeys((k, slots) for k in (2, 4, 7) if k <= block for slots in (k, block))
    rows = []
    for k, slots in [(0, 0), *pairs]:
        arm = f"offer {k} of {slots}" if k else "plain"
        drafter = ["--draft-spec", "draft-dspark", "--draft-model", args.draft, "--draft-n-max", str(slots)] if k else []
        worker = Worker(f"dspark-{os.getpid()}-{k}-{slots}", cfg, drafter)
        try:
            for name, ids in prompts.items():
                n = len(reference[name])
                if k:
                    out, total, rounds = worker.managed(ids, n, k)
                else:
                    out, total, rounds = worker.plain(ids, n), [0] * 6, n - 1
                rows.append({"arm": arm, "prompt": name, "ids": [int(t) for t in out], "rounds": rounds,
                             "offered": int(total[0]), "accepted": int(total[1]), "draft_us": int(total[3])})
        finally:
            (args.out.parent / f"worker-{k}-{slots}.log").write_text(worker.text())
            worker.close()
        print(f"worker {arm}: accepted {sum(r['accepted'] for r in rows if r['arm'] == arm)}", flush=True)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True, help="target GGUF")
    ap.add_argument("--draft", required=True, help="DSpark drafter GGUF")
    ap.add_argument("--n-max", default="block", help="draft lengths to compare, comma separated; 'block' is the drafter's own")
    ap.add_argument("--worker", default="", help="ls-worker-llamacpp: also measure managed decode")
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
    reference = {r["prompt"]: r["ids"] for r in rows if r["leg"] == 0}
    differs = {(d["prompt"], d["at"]): None for arm in result.values() for d in arm["differs"]}
    if differs:
        with server(args, logs / "margins.log") as base:
            for prompt, at in differs:
                differs[prompt, at] = margin(base, prompts[prompt] + reference[prompt][:at])
        for arm in result.values():
            for d in arm["differs"]:
                d["margin"] = differs[d["prompt"], d["at"]]
    worker_rows = managed_rows(args, block, prompts, reference) if args.worker else []
    managed = summarize_managed(worker_rows)
    version = subprocess.run([args.server, "--version"], capture_output=True, text=True, check=False)
    args.out.write_text(json.dumps({
        "model": Path(args.model).name, "draft": Path(args.draft).name,
        "server": (version.stdout + version.stderr).strip().splitlines()[:1],
        "machine": f"{platform.system()} {platform.machine()}, {args.threads} threads",
        "block": block, "taps": tapped, "full_attention_layers": full, "tap_layout": dspark.tap_layout(tapped, full),
        "predict": args.predict, "arms": result, "rows": rows,
        "managed": managed, "managed_rows": worker_rows}, indent=1) + "\n")

    print(f"\n{Path(args.draft).name}: block {block}, taps {tapped}, {dspark.tap_layout(tapped, full)}\n")
    print("| arm | tok/s | speedup | acceptance length | accepted | same tokens as plain |\n|---|---:|---:|---:|---:|---:|")
    for arm, r in result.items():
        rate = "" if r["acceptance_rate"] is None else f"{r['acceptance_rate']:.1%}"
        print(f"| {arm} | {r['tokens_per_second']} | {r['speedup']} | {r['acceptance_length']} | {rate} "
              f"| {r['same_tokens']}/{r['answers']} |")
    for arm, r in result.items():
        for d in r["differs"]:
            print(f"{arm} {d['prompt']}: differs at token {d['at']}, margin of the target there {d['margin']}")
    if managed:
        print("\n| managed worker | acceptance length | accepted | drafter time per round | same tokens as plain |\n"
              "|---|---:|---:|---:|---:|")
        for arm, r in managed.items():
            print(f"| {arm} | {r['acceptance_length']} | {r['acceptance_rate']:.1%} | {r['draft_ms_per_round']} ms "
                  f"| {r['answers'] - len(r['differs'])}/{r['answers']} |")
    return 1 if any(r["differs"] for r in managed.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
