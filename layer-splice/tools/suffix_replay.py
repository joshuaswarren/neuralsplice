#!/usr/bin/env python3
"""Replay recorded greedy decodes through a drafter: how many tokens does a round give, and what is that worth?

The committed panels under receipts/ hold the token IDs of real decodes. A greedy target would emit the same IDs under
any drafter, so each draft can be checked against the recording without a model. The time comes from a measured table of
what a pass of W rows costs (receipts/2026-12-17-rtx3090-verify-cost-w8). This gives the decode time without the
drafter's own time, and the panels do not hold the prompt's IDs, so a draft can only come from the answers.

    python3 layer-splice/tools/suffix_replay.py            # the table, as Markdown
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "layer-splice"))
from layersplice import suffix_spec  # noqa: E402
from layersplice.ls_bench import ngram_draft  # noqa: E402

RECEIPTS = ROOT / "receipts"
# The same 12 prompts on three builds of the model. The answers differ, as samples of one prompt do.
PANELS = {"RTX 3090": "2026-12-17-rtx3090-abba-k7/rows.json",
          "GB10 llama.cpp": "2026-12-17-gb10-llamacpp-dflash2-managed/panel-3190633/rows.json",
          "GB10 PrismML": "2026-12-17-gb10-prismml-dflash2-managed/panel-3286775/rows.json"}
COSTS = {"exact kernels": "cost-split1.out", "stock kernels": "cost-split0.out"}
WIDEST = 7      # proposals, because the cost table ends at 8 rows


def panel(name: str) -> list[list[int]]:
    """One answer per prompt, from the legs without speculation."""
    answers: dict[str, list[int]] = {}
    for row in json.loads((RECEIPTS / PANELS[name]).read_text()):
        if row["arm"] == "S":
            answers.setdefault(row["prompt"], row["ids"])
    return list(answers.values())


def pass_us(name: str) -> list[float]:
    text = (RECEIPTS / "2026-12-17-rtx3090-verify-cost-w8" / COSTS[name]).read_text()
    return [float(ms) * 1000 for ms in re.findall(r"ms_per_batch=([\d.]+)", text)]


class Recorded:
    """A target that emits the recording. Its KV is a count of rows."""

    def __init__(self):
        self.ids, self.rows = [], 0

    def forward(self, ids):
        at = self.rows + 1
        self.rows += len(ids)
        known = self.ids[at:at + len(ids)]
        return np.array(known + [0] * (len(ids) - len(known)), dtype=np.int32), np.ones(len(ids))

    def trim(self, n):
        self.rows = max(0, self.rows - n)


class Reflex:
    """``ManagedReflex`` of splice-core/src/driver.zig: `serve` asks for no draft for a while after drafts lost time."""

    def __init__(self):
        self.plain_us = self.shortfall = self.debt = 0.0
        self.seen, self.cool, self.cool_len, self.price = 0, 0, 4, False

    def begin(self):
        self.seen, self.cool = 0, min(self.cool, 4)

    def pick(self, ceiling):
        if ceiling == 0 or self.price:
            return 0
        if self.cool:
            self.cool -= 1
            return 0
        return ceiling

    def observe(self, counters):
        offered, accepted, _, draft_us, verify_us, commit_us = counters
        self.seen += 1
        verify = verify_us + commit_us
        if not offered:
            if self.seen > 1:
                self.plain_us += (0.25 if self.plain_us else 1) * (verify - self.plain_us)
                if self.price:
                    self.price, self.debt = False, 2.5
            return
        if not self.plain_us:
            self.shortfall = max(0, self.shortfall + 1 - accepted)
            self.price |= self.shortfall > 3
            return
        loss = (draft_us + verify) / self.plain_us - (accepted + 1)
        if loss < 0:
            self.cool_len = 4
        self.debt = max(0, self.debt + loss)
        if self.debt > 5:
            self.cool, self.cool_len, self.debt = self.cool_len, min(2 * self.cool_len, 32), 5


def replay(answers, cost, *, corpus=True, adaptive=True, served=False) -> dict:
    """Decode every answer in turn with the suffix drafter, as one worker would. ``served`` puts Reflex before it."""
    now = [0.0]
    reflex = Reflex() if served else None
    target = Recorded()
    managed = suffix_spec.ManagedSuffix(np, target.forward, target.trim,
                                        corpus_tokens=1 << 16 if corpus else 0, clock=lambda: now[0])
    if adaptive:
        managed.length = suffix_spec.VerifyLength(cost)
    decode, spent, tokens, rounds, offered = target.forward, 0.0, 0, 0, 0

    def timed(ids):
        now[0] += cost[len(ids) - 1] / 1e6
        return decode(ids)
    managed.forward = timed
    for ids in answers:
        target.ids = ids
        managed.feed([])
        done, began = 1, now[0]
        if reflex:
            reflex.begin()
        while done < len(ids):
            k = min(WIDEST, len(ids) - done - 1)
            got, counters = managed.round(ids[done - 1], reflex.pick(k) if reflex else k)
            if reflex:
                reflex.observe(counters)
            assert got == ids[done:done + len(got)], "a round must emit the recording"
            done += len(got)
            rounds, offered = rounds + 1, offered + counters[0]
        spent, tokens = spent + now[0] - began, tokens + len(ids) - 1
        managed.rewind(target.rows)
        target.rows = 0
    return report(tokens, rounds, offered, spent, cost)


def replay_ngram(answers, cost, k) -> dict:
    """The drafter that ls_bench.py uses today: the last place where the last 3, 2 or 1 tokens occurred."""
    spent, tokens, rounds, offered = 0.0, 0, 0, 0
    for ids in answers:
        done = 1
        while done < len(ids):
            draft = ngram_draft(ids[:done], min(k, len(ids) - done - 1))
            held = 0
            while held < len(draft) and draft[held] == ids[done + held]:
                held += 1
            done += held + 1
            spent += cost[len(draft)] / 1e6
            rounds, offered = rounds + 1, offered + len(draft)
        tokens += len(ids) - 1
    return report(tokens, rounds, offered, spent, cost)


def report(tokens, rounds, offered, spent, cost) -> dict:
    return {"tokens": tokens, "rounds": rounds, "offered": offered, "tokens_per_round": tokens / rounds,
            "accepted": (tokens - rounds) / offered if offered else 0.0, "speedup": tokens * cost[0] / 1e6 / spent}


def arms(answers, cost) -> dict[str, dict]:
    return {"n-gram, K=3 (today)": replay_ngram(answers, cost, 3),
            f"n-gram, K={WIDEST}": replay_ngram(answers, cost, WIDEST),
            "suffix, this request, whole draft": replay(answers, cost, corpus=False, adaptive=False),
            "suffix, all answers, whole draft": replay(answers, cost, adaptive=False),
            "suffix, all answers, adaptive": replay(answers, cost),
            "suffix, all answers, whole draft, served": replay(answers, cost, adaptive=False, served=True),
            "suffix, all answers, adaptive, served": replay(answers, cost, served=True)}


def sequences() -> dict[str, list[list[int]]]:
    """12 different prompts, and then the same prompts coming back twice with other answers."""
    first, *later = (panel(name) for name in PANELS)
    return {"12 different prompts": first, "each prompt three times": first + [a for p in later for a in p]}


def main():
    for what, answers in sequences().items():
        for table in COSTS:
            print(f"\n**{what}, {table}**\n\n| drafter | tokens per round | accepted | speedup |\n|---|---:|---:|---:|")
            for arm, r in arms(answers, pass_us(table)).items():
                print(f"| {arm} | {r['tokens_per_round']:.2f} | {r['accepted']:.0%} | {r['speedup']:.2f}x |")


if __name__ == "__main__":
    main()
