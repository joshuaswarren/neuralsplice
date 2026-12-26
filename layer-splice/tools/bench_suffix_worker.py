#!/usr/bin/env python3
"""Decode the same prompts through worker_mlx.py with and without `--draft-spec suffix`, over the real mailbox.

The arms marked "served" get their K from the on/off rule that the Zig driver of `serve` applies to a managed worker.

Every run is one worker process that answers all prompts in turn, as it would behind the door. Plain decode is a worker
without the drafter, one record per token. Each arm runs twice, once in each half of a mirrored order, so that
drift of the machine falls on all of them. No prompt comes twice in one run: an answer the worker has given before would be drafted
from memory.

An answer may leave plain decode only at a near-tie: at the first token that differs, plain decode has to have the arm's
token second, less than ``suffix_spec.TIE`` logits behind. Exits 1 on any other difference.

    python3 layer-splice/tools/bench_suffix_worker.py --model DIR --device cpu --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from layersplice import mailbox as mb  # noqa: E402
from layersplice import suffix_spec  # noqa: E402
from layersplice import worker_mlx as wire  # noqa: E402
from suffix_replay import Reflex  # noqa: E402

CODE = '''def load_config(path):
    with open(path) as handle:
        config = json.load(handle)
    if "name" not in config:
        raise ValueError("config needs a name")
    return config

def save_config(path, config):
    with open(path, "w") as handle:
        json.dump(config, handle, indent=2)

def merge_config(base, extra):
    merged = dict(base)
    for key, value in extra.items():
        merged[key] = value
    return merged
'''
ORDERS = [("Ada", "3 lamps", "Oslo"), ("Ben", "12 chairs", "Lima"), ("Cleo", "1 desk", "Cairo"),
          ("Dan", "7 mugs", "Perth")]
PROMPTS = {
    "code edit": [f"{ask} Return the whole file and nothing else.\n\n```python\n{CODE}```" for ask in (
        "Rename `config` to `settings` everywhere.", "Add a docstring to each function.",
        "Add type hints to each function.", "Change the indentation of the JSON output to 4.")],
    "templated JSON": [
        "Write one JSON object with the keys customer, item, city, status, priority, notes and history for this order. "
        f'Use status "open", priority "normal" and an empty history.\n\nOrder: {who} wants {what} sent to {city}.'
        for who, what, city in ORDERS],
    "chat": ["Explain why the sky is blue.", "Give me a plan for a weekend in Lisbon.",
             "What is the difference between a process and a thread?", "Write a short story about a lighthouse."],
}
SUFFIX = ["--draft-spec", "suffix"]
WHOLE = [*SUFFIX, "--draft-length", "full"]
ARMS = {"plain": [], "whole draft": WHOLE, "adaptive": SUFFIX, "whole draft, served": WHOLE,
        "adaptive, served": SUFFIX, "adaptive, this request only, served": [*SUFFIX, "--draft-corpus-tokens", "0"]}


class Worker:
    def __init__(self, model, device, extra, served=False):
        self.reflex = Reflex() if served else None
        layers = json.loads((Path(model) / "config.json").read_text())["num_hidden_layers"]
        self.session = f"suffixbench{os.getpid()}"
        self.to = mb.ChannelWriter.create(self.session, "in", (1, 4096), "u32")
        mb.ChannelWriter.create(self.session, "out", (1, 4096), "u32").close()
        self.back = mb.ChannelReader.open(self.session, "out", timeout_s=30)
        ready = Path(f"/tmp/{self.session}.ready")
        ready.unlink(missing_ok=True)
        self.process = subprocess.Popen(
            [sys.executable, "-m", "layersplice.worker_mlx", "--model", model, "--layers", f"0:{layers}",
             "--first", "--last", "--session", self.session, "--chan-in", "in", "--chan-out", "out", "--device", device,
             "--ready-file", str(ready), *extra], cwd=ROOT)
        for _ in range(1200):
            if ready.exists():
                return
            if self.process.poll() is not None:
                break
            time.sleep(0.25)
        raise RuntimeError("the worker did not start")

    def send(self, words, flags=0):
        self.to.send_frame(np.array(words, dtype=np.uint32).tobytes(), (1, len(words)), flags)

    def receive(self):
        words, _, flags, _ = self.back.recv_frame(int(600e9))
        return np.frombuffer(words, dtype=np.uint32).tolist(), flags

    def decode(self, prompt, limit, managed):
        """(tokens, seconds after the first token, rounds, counters summed over the rounds)"""
        self.send(prompt)
        tokens, flags = self.receive()
        if self.reflex:
            self.reflex.begin()
        counters, rounds, began = np.zeros(6, dtype=np.int64), 0, time.perf_counter()
        while not flags >> 16 and len(tokens) < limit:
            if managed:
                k = min(suffix_spec.MAX_DRAFT, limit - len(tokens) - 1)
                self.send([tokens[-1], self.reflex.pick(k) if self.reflex else k], wire.MANAGED)
            else:
                self.send([tokens[-1]])
            new, flags = self.receive()
            if managed:
                assert flags & wire.MANAGED_DONE == wire.MANAGED_DONE
                spent = self.receive()[0]
                counters += spent
                if self.reflex:
                    self.reflex.observe(spent)
            tokens += new[:flags >> 16] if flags >> 16 else new
            rounds += 1
        seconds = time.perf_counter() - began
        self.send([0xFFFFFFFF], wire.RESET | wire.COMMIT)
        return tokens, seconds, rounds, counters.tolist()

    def close(self):
        self.send([0], wire.COMMIT | wire.END_OF_SESSION)
        self.process.wait(60)
        self.to.close()
        self.back.close()
        mb.destroy(self.session)


def search_us(xp, request=4096, answers=256):
    """Median time to find and choose a draft after ``request`` tokens, with a full corpus."""
    rng = np.random.default_rng(0)
    phrases = rng.integers(0, 30000, (64, 40))
    speculator = suffix_spec.SuffixSpeculator(xp)
    for _ in range(answers):
        speculator._remember(phrases[rng.integers(0, 64, 102)].reshape(-1).tolist())
    speculator.warm()
    speculator.feed(phrases[rng.integers(0, 64, request // 40)].reshape(-1).tolist())
    times = []
    for anchor in phrases[7].tolist() * 6:
        began = time.perf_counter()
        speculator.draft(anchor)
        times.append((time.perf_counter() - began) * 1e6)
        speculator.feed([anchor])
    return float(np.median(times[40:]))


def plain_choices(path, prompts, answers):
    """For each token of ``answers``: plain decode's best token there, its second, and the logits between them"""
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.models.cache import make_prompt_cache
    model, _ = mlx_lm.load(path)
    out = []
    for prompt, answer in zip(prompts, answers, strict=True):
        cache, rows, ids = make_prompt_cache(model), [], prompt
        for token in answer:
            logits = np.array(model(mx.array([ids]), cache=cache)[0, -1].astype(mx.float32))
            second, best = np.argsort(logits)[-2:].tolist()
            rows.append((best, second, float(logits[best] - logits[second])))
            ids = [token]
        out.append(rows)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--tokens", type=int, default=192)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = [(kind, tokenizer.encode(tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)))
        for kind, texts in PROMPTS.items() for text in texts]
    runs = {arm: [] for arm in ARMS}
    for arm in [*ARMS, *reversed(ARMS)]:
        worker = Worker(args.model, args.device, ARMS[arm], served="served" in arm)
        runs[arm].append([(kind, *worker.decode(ids, args.tokens, bool(ARMS[arm]))) for kind, ids in prompts])
        worker.close()
    answers = [r[1] for r in runs["plain"][0]]
    choices = plain_choices(args.model, [ids for _, ids in prompts], answers)
    if args.json:
        Path(args.json).write_text(json.dumps({"runs": runs, "plain_choices": choices}))

    def speed(passes, kind="all"):
        rows = [r for rows in passes for r in rows if kind in ("all", r[0])]
        return sum(len(r[1]) - 1 for r in rows) / sum(r[2] for r in rows)
    kinds = [*PROMPTS, "all"]
    print(f"| arm | {' | '.join(kinds)} | each run | tokens per round | accepted |\n|---|{'---:|' * (len(kinds) + 3)}")
    for arm, passes in runs.items():
        rows = [r for rows in passes for r in rows]
        offered, accepted = (sum(r[4][i] for r in rows) for i in (0, 1))
        cells = [f"{speed(passes, k):.1f} ({speed(passes, k) / speed(runs['plain'], k):.2f}x)" for k in kinds]
        print(f"| {arm} | {' | '.join(cells)} | {', '.join(f'{speed([rows]):.1f}' for rows in passes)} | "
              f"{sum(len(r[1]) - 1 for r in rows) / sum(r[3] for r in rows):.2f} | {accepted}/{offered} |")
    print("\nTokens per second after the first token, and the ratio to plain decode.")
    print(f"To find and choose a draft after 4096 tokens, with 1M tokens of answers: {search_us(wire.mx):.0f} us "
          f"with MLX, {search_us(np):.0f} us with numpy on the host.")
    ties = sum(margin < suffix_spec.TIE for rows in choices for _, _, margin in rows)
    print(f"Plain decode has {ties} near-ties in {sum(map(len, answers))} tokens.\n")
    differ = wrong = 0
    for arm, passes in runs.items():
        for run, rows in enumerate(passes):
            for i, (row, answer) in enumerate(zip(rows, answers, strict=True)):
                if row[1] == answer:
                    continue
                differ += 1
                at = next((j for j, (x, y) in enumerate(zip(row[1], answer, strict=False)) if x != y), None)
                best, second, margin = choices[i][at] if at is not None else (None, None, None)
                tie = at is not None and (best, second) == (answer[at], row[1][at]) and margin < suffix_spec.TIE
                wrong += not tie
                print(f"{'near-tie' if tie else 'WRONG'}: {arm}, run {run}, prompt {i}, token {at}: "
                      f"plain decode has {best} then {second}, margin {margin}")
    print(f"{differ} of {len(prompts) * sum(map(len, runs.values()))} answers differ from the first plain run, "
          f"{wrong} of them not at a near-tie.")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
