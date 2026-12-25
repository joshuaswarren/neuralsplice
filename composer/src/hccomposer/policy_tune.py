"""Policy tuning for one model on one machine: propose, measure, verify, save.

The Neural Conductor's routing is only as good as the numbers behind it. This
module produces those numbers for a specific model (SelfForge-35B, or any served
engine) on the machine it will run on, and refuses to save a config that is not
lossless.

It composes three pieces the repo already has rather than reimplementing them:

- `engine.bench` measures real prefill (TTFT) and decode (tok/s), warming the
  engine and using a fresh nonce per call so no prefix cache can flatter it.
- `parity.run_parity_gate` decides losslessness, including the case a shared GPU
  creates: if the reference itself changes between runs, nothing can be verified.
- `parity.ParityLedger` records the fingerprint of every config admitted.

Rules, each pinned by a test:

- A config that fails parity is never chosen, however fast.
- A measurement the machine cannot make stable yields no winner, not a wrong one.
- A candidate whose bench fails does not disqualify the others.
- Every measured number is written to the profile, so the choice can be audited.
"""

from __future__ import annotations

import json
import math
import os
import secrets
import socket
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from hccomposer import engine
from hccomposer.engine import BenchPoint, OpenAICompletions
from hccomposer.parity import ParityReceipt, fingerprint, run_parity_gate

VERSION = 1
Objective = Literal["total", "ttft"]
# Tokens a tuning request decodes beyond its prompt. The planner's default
# output is 256, so total time is scored over a request of that shape.
OUTPUT_TOKENS = 256

Config = str
Bench = Callable[[Config], Sequence[BenchPoint]]
Parity = Callable[[Config], ParityReceipt]


class UnsupportedProfile(Exception):
    """A policy profile written by a newer or otherwise unreadable version."""


@dataclass(frozen=True)
class Candidate:
    config: Config
    ttft_s: float
    decode_tok_per_s: float
    total_s: float
    parity_passed: bool
    parity_fingerprint: str | None = None
    reasons: tuple[str, ...] = ()
    vram_bytes: int | None = None
    zero_ulp: bool | None = None

    def as_json(self) -> dict:
        return {
            "config": self.config,
            "ttft_s": self.ttft_s,
            "decode_tok_per_s": self.decode_tok_per_s,
            "total_s": self.total_s,
            "parity_passed": self.parity_passed,
            "parity_fingerprint": self.parity_fingerprint,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class Tuned:
    chosen: Config | None
    profile: Mapping[str, object]
    # Per candidate: why it was not chosen. Lossy, unmeasurable or unverifiable.
    rejected: Mapping[Config, tuple[str, ...]]
    unverified: Mapping[Config, tuple[str, ...]]


def _score(points: Sequence[BenchPoint]) -> tuple[float, float, float] | None:
    """(ttft_s, decode_tok_per_s, total_s) for a request, or None if unmeasurable."""
    if not points:
        return None
    # The shortest prompt is the decode request: its prefill is TTFT and its
    # decode rate is the steady state. A single point is the common case.
    point = min(points, key=lambda p: p.prompt_tokens)
    # nan slips a bare <= 0 (nan <= 0 is False): a nan decode rate or ttft would
    # ride into the winner pick as the first measured candidate and win the
    # profile, because every comparison against a nan is False. inf passes the
    # gate too and poisons the recorded totals. Both are unmeasurable here.
    if point.decode_s_per_token <= 0:
        return None
    try:
        measurable = math.isfinite(point.decode_s_per_token) and math.isfinite(point.prefill_s)
    except OverflowError:
        return None  # a whole number past the float range is unmeasurable, not a crash
    if not measurable:
        return None
    ttft = point.prefill_s
    tok_per_s = 1.0 / point.decode_s_per_token
    return ttft, tok_per_s, ttft + OUTPUT_TOKENS * point.decode_s_per_token


def _unstable(receipt: ParityReceipt) -> list[str]:
    """Why this receipt cannot verify a config, if it cannot.

    Stability is per prompt (`PromptResult`): the gate runs each side more than
    once and records whether its own output repeated. An unstable reference is
    the shared-GPU case, where continuous batching changes reduction order at
    near-tie logits; against a moving reference nothing can be verified.
    """
    reasons = []
    if any(not p.reference_stable for p in receipt.prompts):
        reasons.append("unstable reference: its output changes between runs, so nothing can be verified against it")
    if any(not p.candidate_stable for p in receipt.prompts):
        reasons.append("unstable candidate: its output changes between runs")
    return reasons


def tune(
    *,
    candidates: Sequence[Config],
    bench: Bench,
    parity: Parity,
    objective: Objective = "total",
    model: str = "",
    host: str = "",
) -> Tuned:
    """Measure and verify each candidate; choose the best lossless one.

    `bench` and `parity` are called once per candidate and are injectable, so
    the tuner is testable with no engine. A candidate is:

    - rejected, if parity fails: it is lossy, and no speed makes up for that;
    - unverified, if the machine could not measure or verify it: there is no
      honest number for it, so it cannot be chosen;
    - otherwise measured, and eligible.
    """
    measured: list[Candidate] = []
    rejected: dict[Config, tuple[str, ...]] = {}
    unverified: dict[Config, tuple[str, ...]] = {}
    for config in candidates:
        try:
            scores = _score(bench(config))
        except (ValueError, OSError) as error:
            unverified[config] = (f"unmeasurable: {error}",)
            continue
        if scores is None:
            unverified[config] = ("unmeasurable: no decode rate",)
            continue
        receipt = parity(config)
        unstable = _unstable(receipt)
        ttft, tok_per_s, total = scores
        candidate = Candidate(
            config=config,
            ttft_s=ttft,
            decode_tok_per_s=tok_per_s,
            total_s=total,
            parity_passed=receipt.passed and not unstable,
            parity_fingerprint=receipt.fingerprint,
            reasons=receipt.reasons,
        )
        if unstable:
            unverified[config] = tuple(unstable)
            continue
        if not receipt.passed:
            rejected[config] = receipt.reasons or ("parity failed",)
            continue
        measured.append(candidate)

    chosen = None
    if measured:
        key = (lambda c: c.ttft_s) if objective == "ttft" else (lambda c: c.total_s)
        chosen = min(measured, key=key).config
    # Every candidate is recorded with its numbers, including the rejected, so
    # a reader can see what was tried and why it lost.
    ordered = sorted(measured, key=lambda c: (c.total_s, c.config))
    profile = {
        "version": VERSION,
        "model": model,
        "host": host,
        "objective": objective,
        "output_tokens": OUTPUT_TOKENS,
        "chosen": chosen,
        "candidates": [c.as_json() for c in ordered],
    }
    return Tuned(chosen=chosen, profile=profile, rejected=rejected, unverified=unverified)


def tune_served(
    *,
    url: str,
    reference: str,
    candidates: Sequence[Config],
    objective: Objective = "total",
    model: str = "",
    host: str = "",
    tie_margin: float = 0.0,
    repeats: int = 2,
    _engine=None,
    _gate=None,
    _clock=None,
    _nonce=None,
    _lengths: Sequence[int] = (512, 2048),
    _decode_tokens: int = 64,
) -> Tuned:
    """Tune policy configs that one server exposes as model aliases.

    An engine that serves several policy configs does so under distinct model
    names on one base URL. Each alias is measured with the real `bench` and
    gated with the real `run_parity_gate` against `reference`, the engine's own
    default. The reference is what the candidates are judged against, so it is
    never a candidate: judging it against itself would pass trivially.

    `tie_margin` is 0 by default: strict token-exact. A shared GPU can make a
    correct config diverge at a near-tie (continuous batching changes reduction
    order), and an unstable reference is reported as unverifiable rather than
    blamed on the candidate. Widen the margin only deliberately.
    """
    if reference in candidates:
        raise ValueError(f"the reference {reference!r} is what candidates are judged against, not a candidate")
    engine_cls = _engine or OpenAICompletions
    gate = _gate or run_parity_gate
    clock = _clock or time.monotonic
    nonce = _nonce or secrets.token_hex

    def bench(config: Config) -> tuple[BenchPoint, ...]:
        return engine.bench(
            engine_cls(url, config),
            _lengths,
            decode_tokens=_decode_tokens,
            clock=clock,
            nonce=nonce,
        )

    def parity(config: Config) -> ParityReceipt:
        return gate(
            engine_cls(url, reference),
            engine_cls(url, config),
            mode=f"policy:{reference}->{config}",
            fingerprint=fingerprint({"url": url, "reference": reference, "candidate": config}),
            created_at=datetime.now(UTC).isoformat(),
            max_new_tokens=_decode_tokens,
            repeats=repeats,
            max_logprob_delta=None,
            tie_margin=tie_margin,
        )

    return tune(
        candidates=candidates,
        bench=bench,
        parity=parity,
        objective=objective,
        model=model or reference,
        host=host or socket.gethostname(),
    )


def save(result: Tuned, path: Path) -> None:
    """Atomic: a reader never sees a half-written policy."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(result.profile, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, target)


def load(path: Path) -> Tuned:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") != VERSION:
        raise UnsupportedProfile(f"policy profile version {data.get('version')!r} is not {VERSION}")
    candidates = [Candidate(**{**c, "reasons": tuple(c.get("reasons", ()))}) for c in data["candidates"]]
    rejected = {c.config: c.reasons for c in candidates if not c.parity_passed and c.reasons}
    return Tuned(chosen=data.get("chosen"), profile=data, rejected=rejected, unverified={})
