"""Multi-row batched verify and built-in MTP bench for Ternary-Bonsai PTQ1_0.

PrismML's llama.cpp fork is the engine that decodes a PTQ1_0 pack and hosts
the MTP head that pack ships. This harness asks that server to score every
draft row in one completion, then reads the verify staircase and the MTP
acceptance the server measured.

It does not score rows one POST at a time. A sequential fallback would time
a different kernel than the batch the router prices, so a reply that is not
marked batched is an error, not a retry.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from hccomposer.engine import OpenAICompletions
from hccomposer.staircut import StairTable, expected_committed


def _measurable(v: Any) -> bool:
    """A finite non-bool number; a JSON whole number past the float range
    overflows `math.isfinite` itself, and `NaN`/`Infinity` parse from wire
    JSON under the default decoder — neither is a measurement."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


def _count(v: Any) -> bool:
    """A whole non-bool number small enough to survive a `float()` call."""
    return type(v) is int and _measurable(v)

BONSAI_PTQ1 = "Ternary-Bonsai-2.5-27B-PTQ1_0"
DEFAULT_WIDTHS = (1, 4, 8, 16)
CONTRACT = "ns-mtp-verify/v1"
# Workbook #242: a fixed seed so a Spark or CUDA rerun asks for the same rows.
DEFAULT_SEED = 242


def draft_rows(width: int, length: int, seed: int) -> tuple[tuple[int, ...], ...]:
    """Deterministic token ids. No weights, no tokenizer."""
    if width < 1 or length < 1:
        raise ValueError("width and length must be >= 1")
    rows = []
    for row in range(width):
        tokens = []
        state = (seed + row * 0x9E3779B1) & 0xFFFFFFFF
        for _ in range(length):
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
            tokens.append(1 + (state % 32000))
        rows.append(tuple(tokens))
    return tuple(rows)


def verify_body(rows: Sequence[Sequence[int]], *, builtin_mtp: bool) -> dict[str, Any]:
    if not rows or any(len(row) < 1 for row in rows):
        raise ValueError("a batched verify needs at least one non-empty row")
    return {
        "version": 1,
        "contract": CONTRACT,
        "rows": [list(row) for row in rows],
        "builtin_mtp": builtin_mtp,
        "batched": True,
    }


@dataclass(frozen=True)
class VerifyReply:
    rows: int
    accepted: tuple[int, ...]
    verify_ms: float
    drafted: int | None = None
    mtp_accepted: int | None = None
    draft_ms: float | None = None


def parse_verify(reply: Mapping[str, Any], expected_rows: int) -> VerifyReply:
    block = reply.get("ns_mtp_verify")
    if not isinstance(block, Mapping) or block.get("batched") is not True:
        raise ValueError(
            "engine did not run a multi-row batched verify; refusing to score rows one at a time"
        )
    if block.get("version") != 1 or block.get("contract") != CONTRACT:
        raise ValueError("verify reply is not ns-mtp-verify/v1")
    if not _count(block.get("rows")) or block["rows"] != expected_rows:
        raise ValueError(f"verify reply scored {block.get('rows')} rows, requested {expected_rows}")
    accepted = block.get("accepted")
    if not isinstance(accepted, list) or len(accepted) != expected_rows or any(
        not _count(n) or n < 0 for n in accepted
    ):
        raise ValueError("accepted must be one non-negative int per row")
    verify_ms = block.get("verify_ms")
    if not _measurable(verify_ms) or verify_ms < 0:
        raise ValueError("verify_ms must be a finite non-negative number from the server")
    mtp = block.get("mtp")
    drafted = mtp_accepted = draft_ms = None
    if mtp is not None:
        if not isinstance(mtp, Mapping):
            raise ValueError("mtp block must be an object")
        drafted = mtp.get("drafted")
        mtp_accepted = mtp.get("accepted")
        draft_ms = mtp.get("draft_ms")
        if not _count(drafted) or drafted < 1:
            raise ValueError("built-in MTP drafted count must be a positive int")
        if not _count(mtp_accepted) or not 0 <= mtp_accepted <= drafted:
            raise ValueError("built-in MTP accepted count must lie in [0, drafted]")
        if not _measurable(draft_ms) or draft_ms < 0:
            raise ValueError("built-in MTP draft_ms must be finite and non-negative")
    return VerifyReply(expected_rows, tuple(accepted), float(verify_ms), drafted, mtp_accepted, draft_ms)


@dataclass(frozen=True)
class WidthSample:
    rows: int
    verify_ms: float
    accepted: tuple[int, ...]


@dataclass(frozen=True)
class MtpReport:
    model: str
    widths: tuple[int, ...]
    verify_ms: tuple[float, ...]
    drafted: int
    accepted: int
    acceptance: float
    draft_ms: float
    widest_verify_ms: float
    committed_per_ms: float


def _widths(widths: Sequence[int]) -> tuple[int, ...]:
    chosen = tuple(widths)
    if not chosen or chosen != tuple(sorted(set(chosen))) or chosen[0] < 1:
        raise ValueError("widths must be unique, ascending and >= 1")
    return chosen


def run_mtp_bench(
    engine: OpenAICompletions,
    widths: Sequence[int] = DEFAULT_WIDTHS,
    *,
    clock: Callable[[], float],
    prompt: str = "Workbook 242 MTP verify",
    row_length: int = 8,
    seed: int = DEFAULT_SEED,
) -> MtpReport:
    """One POST per width, every row of that width in that POST. MTP on the widest."""
    chosen = _widths(widths)
    samples: list[WidthSample] = []
    mtp: VerifyReply | None = None
    for width in chosen:
        rows = draft_rows(width, row_length, seed + width)
        builtin = width == chosen[-1]
        start = clock()
        reply = engine.complete(prompt, 1, ns_mtp_verify=verify_body(rows, builtin_mtp=builtin))
        if clock() - start < 0:
            raise ValueError("clock went backwards during verify")
        parsed = parse_verify(reply, width)
        if builtin and parsed.drafted is None:
            raise ValueError("widest verify did not include the built-in MTP block")
        if not builtin and parsed.drafted is not None:
            raise ValueError("MTP block is only read from the widest batched verify")
        samples.append(WidthSample(width, parsed.verify_ms, parsed.accepted))
        if builtin:
            mtp = parsed
    assert mtp is not None and mtp.drafted is not None and mtp.mtp_accepted is not None and mtp.draft_ms is not None
    table = StairTable(tuple((sample.rows, sample.verify_ms) for sample in samples))
    widest = samples[-1].verify_ms
    # The staircase must agree with the samples; a flat or inverted step is still a measurement.
    if table.verify_ms(chosen[-1]) != widest:
        raise ValueError("stair table did not price the widest verify")
    committed = expected_committed(float(mtp.mtp_accepted), mtp.drafted)
    per_ms = committed / (widest + mtp.draft_ms) if widest + mtp.draft_ms > 0 else 0.0
    return MtpReport(
        model=engine.model,
        widths=chosen,
        verify_ms=tuple(sample.verify_ms for sample in samples),
        drafted=mtp.drafted,
        accepted=mtp.mtp_accepted,
        acceptance=mtp.mtp_accepted / mtp.drafted,
        draft_ms=float(mtp.draft_ms),
        widest_verify_ms=widest,
        committed_per_ms=per_ms,
    )
