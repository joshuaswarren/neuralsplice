from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, assert_never, get_args

from hccomposer.linkprobe import LinkMeasurement

Objective = Literal["total", "ttft"]
# batched: the target scores all drafted tokens in one forward pass (prefill cost per token);
# sequential: it can only score one token per pass, as llama.cpp over HTTP without prompt logprobs.
Scoring = Literal["batched", "sequential"]


def _finite(value) -> bool:
    # math.isfinite converts to a C double, so an int past the float range
    # (a JSON like 1e400) raises OverflowError instead of returning False.
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _finite_nonneg(value) -> bool:
    return _finite(value) and value >= 0


@dataclass(frozen=True)
class ModelShape:
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    kv_bytes_per_elem: float
    # Shared-latent models (deepseek_v41) keep KV in a few source layers,
    # not one cache per layer: when set, this exact per-token figure wins
    # over the dense n_layers formula below.
    kv_per_token_override: float | None = None

    def __post_init__(self) -> None:
        for field in ("n_layers", "n_heads", "n_kv_heads", "head_dim"):
            value = getattr(self, field)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{field} must be a positive integer, got {value!r}")
        if not _finite(self.kv_bytes_per_elem) or self.kv_bytes_per_elem <= 0:
            raise ValueError(f"kv_bytes_per_elem must be a positive byte count, got {self.kv_bytes_per_elem!r}")
        if self.kv_per_token_override is not None and (
            not _finite(self.kv_per_token_override) or self.kv_per_token_override < 0
        ):
            raise ValueError(
                f"kv_per_token_override must be None or a non-negative byte count, got {self.kv_per_token_override!r}"
            )

    @property
    def kv_bytes_per_token(self) -> float:
        if self.kv_per_token_override is not None:
            return self.kv_per_token_override
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * self.kv_bytes_per_elem

    @property
    def attention_width(self) -> int:
        return self.n_heads * self.head_dim

    @classmethod
    def from_hf_config(cls, config: Mapping[str, Any], kv_bytes_per_elem: float) -> ModelShape:
        t = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
        if "kv_lora_rank" in t:
            raise ValueError("latent (MLA) attention has no per-head KV shape; give measured costs instead")
        if t.get("kv_source_layer_ids") or t.get("compress_ratios"):
            # Shared-latent MLA (deepseek_v41): kv sources pool one
            # latent per `ratio` tokens, and index-source layers add one
            # index key per pooled group. Price the growth, not 40 dense
            # layers (which overshoots ~25x here).
            heads = t["num_attention_heads"]
            lat = t.get("head_dim") or t["hidden_size"] // heads
            idx_dim = t.get("index_head_dim") or 0
            ratios = t.get("compress_ratios") or []
            idx_src = set(t.get("index_source_layer_ids") or [])
            per_elem = 0.0
            for s in t.get("kv_source_layer_ids") or []:
                r = ratios[s] if 0 <= s < len(ratios) and ratios[s] else 1
                per_elem += lat / r + (idx_dim / r if s in idx_src else 0)
            return cls(
                n_layers=t["num_hidden_layers"],
                n_heads=heads,
                n_kv_heads=t.get("num_key_value_heads") or heads,
                head_dim=lat,
                kv_bytes_per_elem=kv_bytes_per_elem,
                kv_per_token_override=per_elem * kv_bytes_per_elem,
            )
        heads = t["num_attention_heads"]
        return cls(
            n_layers=t["num_hidden_layers"],
            n_heads=heads,
            n_kv_heads=t.get("num_key_value_heads") or heads,
            head_dim=t.get("head_dim") or t["hidden_size"] // heads,
            kv_bytes_per_elem=kv_bytes_per_elem,
        )


@dataclass(frozen=True)
class EngineCost:
    name: str
    prefill_s: tuple[float, float, float]
    decode_s: tuple[float, float]
    basis: Literal["measured", "roofline", "given"]
    # How fast the engine hands its KV state out and takes one in; None until measured.
    kv_export_Bps: float | None = None
    kv_import_Bps: float | None = None

    def __post_init__(self) -> None:
        for field, arity in (("prefill_s", 3), ("decode_s", 2)):
            coeffs = getattr(self, field)
            if (not isinstance(coeffs, (tuple, list)) or len(coeffs) != arity
                    or any(not _finite_nonneg(c) for c in coeffs)):
                raise ValueError(f"{field} must be {arity} finite non-negative coefficients, got {coeffs!r}")
        for field in ("kv_export_Bps", "kv_import_Bps"):
            value = getattr(self, field)
            if value is not None and (not _finite(value) or value <= 0):
                raise ValueError(f"{field} must be None or a positive bandwidth, got {value}")

    def prefill(self, tokens: int) -> float:
        p0, p1, p2 = self.prefill_s
        return p0 + p1 * tokens + p2 * tokens * tokens

    def decode(self, context: int) -> float:
        d0, d1 = self.decode_s
        return d0 + d1 * context

    def decode_run(self, first_context: int, tokens: int) -> float:
        d0, d1 = self.decode_s
        return tokens * d0 + d1 * (tokens * first_context + tokens * (tokens - 1) / 2)


def roofline_cost(
    name: str,
    shape: ModelShape,
    *,
    active_params: float,
    weight_bytes: float,
    peak_flops: float,
    memory_Bps: float,
    compute_efficiency: float,
    memory_efficiency: float,
) -> EngineCost:
    flops = peak_flops * compute_efficiency
    bandwidth = memory_Bps * memory_efficiency
    return EngineCost(
        name,
        (0.0, 2 * active_params / flops, 2 * shape.n_layers * shape.attention_width / flops),
        (weight_bytes / bandwidth, shape.kv_bytes_per_token / bandwidth),
        "roofline",
    )


def _solve(a: list[list[float]], b: list[float]) -> list[float] | None:
    n = len(b)
    m = [[*row, b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-300:
            return None
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(n):
            if r != col:
                f = m[r][col] / m[col][col]
                m[r] = [x - f * y for x, y in zip(m[r], m[col], strict=True)]
    return [m[i][n] / m[i][i] for i in range(n)]


_PREFILL_TERMS = ((0, 1, 2), (0, 1), (1, 2), (1,), (0, 2), (2,), (0,))
_DECODE_TERMS = ((0, 1), (0,), (1,))


def _fit_nonnegative(
    points: Sequence[tuple[float, float]], candidates: Sequence[tuple[int, ...]], width: int
) -> tuple[float, ...]:
    """Least-squares polynomial with non-negative coefficients. Every candidate term set is
    solved exactly; an equal residual keeps the earlier candidate."""
    distinct = len({x for x, _ in points})
    if not distinct:
        raise ValueError("at least one measured point is required")
    scale = max(abs(x) for x, _ in points) or 1.0
    best: tuple[float, tuple[float, ...]] | None = None
    for terms in candidates:
        if len(terms) > distinct:
            continue
        rows = [[(x / scale) ** p for p in terms] for x, _ in points]
        normal = [[sum(r[i] * r[j] for r in rows) for j in range(len(terms))] for i in range(len(terms))]
        rhs = [sum(r[i] * y for r, (_, y) in zip(rows, points, strict=True)) for i in range(len(terms))]
        solution = _solve(normal, rhs)
        if solution is None or any(c < 0 for c in solution):
            continue
        fitted = [sum(c * v for c, v in zip(solution, r, strict=True)) for r in rows]
        residual = sum((f - y) ** 2 for f, (_, y) in zip(fitted, points, strict=True))
        if best is None or residual < best[0] * (1 - 1e-9) - 1e-30:
            by_power = {p: c / scale**p for p, c in zip(terms, solution, strict=True)}
            best = (residual, tuple(by_power.get(p, 0.0) for p in range(width)))
    if best is None:
        raise ValueError("no non-negative fit exists for these points")
    return best[1]


def fit_engine_cost(
    name: str, prefill_points: Sequence[tuple[float, float]], decode_points: Sequence[tuple[float, float]]
) -> EngineCost:
    p0, p1, p2 = _fit_nonnegative(prefill_points, _PREFILL_TERMS, 3)
    d0, d1 = _fit_nonnegative(decode_points, _DECODE_TERMS, 2)
    return EngineCost(name, (p0, p1, p2), (d0, d1), "measured")


@dataclass(frozen=True)
class LinkCost:
    name: str
    rtt_s: float
    Bps: float

    def __post_init__(self) -> None:
        if not _finite(self.rtt_s) or self.rtt_s < 0:
            raise ValueError(f"rtt_s must be a finite non-negative number, got {self.rtt_s}")
        if not _finite(self.Bps) or self.Bps <= 0:
            raise ValueError(f"Bps must be a positive bandwidth, got {self.Bps}")

    @classmethod
    def from_measurement(
        cls, name: str, m: LinkMeasurement, direction: Literal["up", "down", "min"] = "min"
    ) -> LinkCost:
        Bps = {"up": m.up_Bps, "down": m.down_Bps, "min": min(m.up_Bps, m.down_Bps)}[direction]
        return cls(name, m.rtt_p50_us / 1e6, Bps)


@dataclass(frozen=True)
class Request:
    prompt_tokens: int
    output_tokens: int

    def __post_init__(self) -> None:
        # The counts multiply float coefficients in prefill()/decode_run(), so
        # an integer outside the float range raised a bare OverflowError
        # mid-estimate, and a negative count priced a plan below every honest
        # one (negative total_s wins every min). admission.py's _number makes
        # the same refusal for the same reason; 2**53 keeps every count
        # float-exact.
        for field in ("prompt_tokens", "output_tokens"):
            value = getattr(self, field)
            if type(value) is not int or not 0 <= value <= 2**53:
                raise ValueError(
                    f"{field} must be an integer in [0, 2**53], got {value!r}")


def mode_label(kind: str, engines: tuple[str, ...], link: str | None = None) -> str:
    """Label a mode from its declared names, even before its costs are loaded."""
    if kind == "single":
        return f"single:{engines[0]}"
    return f"{kind}:{engines[0]}->{engines[1]} via {link}"


@dataclass(frozen=True)
class Single:
    engine: EngineCost

    @property
    def label(self) -> str:
        return mode_label("single", (self.engine.name,))


@dataclass(frozen=True)
class SpecFabric:
    draft: EngineCost
    target: EngineCost
    link: LinkCost
    acceptance: float
    scoring: Scoring
    max_draft: int = 16
    wire_bytes_per_draft_token: int = 64
    # fixed per-round cost the engine costs cannot see: door session
    # bookkeeping plus the verifier's rollback work (KV rewind or
    # checkpoint/restore on caches that refuse partial seq_rm —
    # measured ~0.2 s/round on a hybrid 27B). Zero means unpriced.
    round_overhead_s: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.acceptance, bool) \
                or not isinstance(self.acceptance, (int, float)) \
                or not 0.0 <= self.acceptance <= 1.0:
            raise ValueError(f"acceptance must be in [0, 1], got {self.acceptance}")
        if self.scoring not in get_args(Scoring):
            raise ValueError(f"scoring must be one of {get_args(Scoring)}, got {self.scoring!r}")
        # range(1, max_draft + 1) feeds min() in estimate: an empty one is a bare
        # ValueError there, and a non-int crashes range with TypeError.
        if isinstance(self.max_draft, bool) or not isinstance(self.max_draft, int) \
                or self.max_draft < 1:
            raise ValueError(f"max_draft must be a positive integer, got {self.max_draft}")
        # Both price real work per round: a negative or non-finite figure
        # underprices specfabric silently instead of refusing.
        if not _finite_nonneg(self.wire_bytes_per_draft_token):
            raise ValueError(f"wire_bytes_per_draft_token must be a finite number >= 0, "
                             f"got {self.wire_bytes_per_draft_token}")
        if not _finite_nonneg(self.round_overhead_s):
            raise ValueError(f"round_overhead_s must be a finite non-negative number, got {self.round_overhead_s!r}")

    @property
    def label(self) -> str:
        return mode_label("specfabric", (self.draft.name, self.target.name), self.link.name)


@dataclass(frozen=True)
class XKVBridge:
    prefill: EngineCost
    decode: EngineCost
    link: LinkCost
    shape: ModelShape
    layer_pipelined: bool
    handoff_s: float

    def __post_init__(self) -> None:
        if not _finite_nonneg(self.handoff_s):
            raise ValueError(f"handoff_s must be a finite non-negative number, got {self.handoff_s!r}")
        if not isinstance(self.layer_pipelined, bool):
            raise ValueError(f"layer_pipelined must be a bool, got {self.layer_pipelined!r}")

    @property
    def label(self) -> str:
        return mode_label("xkv", (self.prefill.name, self.decode.name), self.link.name)


@dataclass(frozen=True)
class UnifiedMemoryKV:
    """In-process prefill/decode sharing one IOSurface; no network or KV export."""

    prefill: EngineCost
    decode: EngineCost
    attach_s: float

    def __post_init__(self) -> None:
        if not _finite_nonneg(self.attach_s):
            raise ValueError("attach_s must be a finite non-negative duration")

    @property
    def label(self) -> str:
        return mode_label("unified-kv", (self.prefill.name, self.decode.name), "iosurface")


Mode = Single | SpecFabric | XKVBridge | UnifiedMemoryKV


@dataclass(frozen=True)
class Estimate:
    label: str
    ttft_s: float
    total_s: float
    detail: str


def expected_tokens_per_round(acceptance: float, drafts: int) -> float:
    if acceptance >= 1.0:
        return drafts + 1.0
    return (1.0 - acceptance ** (drafts + 1)) / (1.0 - acceptance)


def _specfabric_round(mode: SpecFabric, context: int, drafts: int) -> float:
    draft_s = drafts * mode.draft.decode(context)
    wire_s = mode.link.rtt_s + drafts * mode.wire_bytes_per_draft_token / mode.link.Bps
    per_draft_s = mode.target.prefill_s[1] if mode.scoring == "batched" else mode.target.decode(context)
    verify_s = mode.target.decode(context) + drafts * per_draft_s
    return draft_s + wire_s + verify_s + mode.round_overhead_s


def estimate(mode: Mode, request: Request) -> Estimate:
    prompt, remaining = request.prompt_tokens, max(0, request.output_tokens - 1)
    match mode:
        case Single(engine):
            ttft = engine.prefill(prompt)
            return Estimate(mode.label, ttft, ttft + engine.decode_run(prompt + 1, remaining), "")
        case SpecFabric():
            context = prompt + request.output_tokens // 2
            per_token, drafts = min(
                (_specfabric_round(mode, context, k) / expected_tokens_per_round(mode.acceptance, k), k)
                for k in range(1, mode.max_draft + 1)
            )
            ttft = mode.target.prefill(prompt)
            start = max(ttft, mode.draft.prefill(prompt) + mode.link.rtt_s)
            detail = f"k={drafts}, {expected_tokens_per_round(mode.acceptance, drafts):.2f} tokens/round"
            return Estimate(mode.label, ttft, start + remaining * per_token, detail)
        case XKVBridge():
            prefill_s = mode.prefill.prefill(prompt)
            kv_bytes = prompt * mode.shape.kv_bytes_per_token
            stages = (mode.prefill.kv_export_Bps, mode.link.Bps, mode.decode.kv_import_Bps)
            transfer_s = sum(kv_bytes / Bps for Bps in stages if Bps is not None)
            if mode.layer_pipelined:
                moved = max(prefill_s, transfer_s) + min(prefill_s, transfer_s) / mode.shape.n_layers
            else:
                moved = prefill_s + transfer_s
            start = mode.handoff_s + mode.link.rtt_s + moved
            detail = f"KV {kv_bytes / 2**20:.1f} MiB in {transfer_s:.3f} s"
            if None in stages:
                detail += " (an unmeasured KV export or import stage counts as free)"
            # The descriptor carries the prefill node's first token (xkv node.py measures ttft
            # as its arrival), so ttft ends at prefill — but it still pays the session handoff
            # and the hop out and back, the same setup `start` charges.
            ttft = mode.handoff_s + mode.link.rtt_s + prefill_s
            return Estimate(mode.label, ttft, start + mode.decode.decode_run(prompt + 1, remaining), detail)
        case UnifiedMemoryKV():
            ttft = mode.prefill.prefill(prompt)
            # The prefill backend emits token one. Attach only if the GPU must
            # continue, and never bill for a serialized KV payload.
            total = ttft
            if remaining:
                total += mode.attach_s + mode.decode.decode_run(prompt + 1, remaining)
            return Estimate(mode.label, ttft, total, "IOSurface attach; no KV transfer")
        case _:
            assert_never(mode)


@dataclass(frozen=True)
class Plan:
    request: Request
    chosen: Estimate
    estimates: tuple[Estimate, ...]
    gated: tuple[str, ...]


def _key(objective: Objective) -> Callable[[Estimate], float]:
    return (lambda e: e.total_s) if objective == "total" else (lambda e: e.ttft_s)


def choose(
    modes: Sequence[Mode], request: Request, *, active: Callable[[Mode], bool], objective: Objective = "total"
) -> Plan:
    if not any(isinstance(m, Single) for m in modes):
        raise ValueError("at least one single-engine mode is required as the parity reference")
    estimates = tuple(estimate(m, request) for m in modes)
    allowed = [isinstance(m, Single) or active(m) for m in modes]
    eligible = [e for e, ok in zip(estimates, allowed, strict=True) if ok]
    gated = tuple(e.label for e, ok in zip(estimates, allowed, strict=True) if not ok)
    return Plan(request, min(eligible, key=_key(objective)), estimates, gated)


def specfabric_break_even_acceptance(mode: SpecFabric, request: Request) -> float | None:
    """Smallest acceptance rate at which `mode` beats its own target engine running alone."""
    baseline = estimate(Single(mode.target), request).total_s

    def wins(acceptance: float) -> bool:
        return estimate(replace(mode, acceptance=acceptance), request).total_s < baseline

    if not wins(1.0):
        return None
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if wins(mid) else (mid, hi)
    return hi


@dataclass(frozen=True)
class Segment:
    first_prompt_tokens: int
    last_prompt_tokens: int
    winner: str


def crossover_segments(
    modes: Sequence[Mode],
    output_tokens: int,
    *,
    min_prompt: int = 16,
    max_prompt: int = 131072,
    steps_per_octave: int = 8,
    objective: Objective = "total",
) -> tuple[Segment, ...]:
    """Winner per prompt length; each boundary is the exact first prompt length where the winner changes."""
    key = _key(objective)

    def winner(prompt: int) -> str:
        return min((estimate(m, Request(prompt, output_tokens)) for m in modes), key=key).label

    octaves = math.log2(max_prompt / min_prompt)
    grid = sorted(
        {min_prompt, max_prompt}
        | {round(min_prompt * 2 ** (i / steps_per_octave)) for i in range(int(octaves * steps_per_octave) + 1)}
    )
    grid = [p for p in grid if min_prompt <= p <= max_prompt]
    segments: list[Segment] = []
    start, current = grid[0], winner(grid[0])
    for prev, nxt in itertools.pairwise(grid):
        if winner(nxt) == current:
            continue
        lo, hi = prev, nxt
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if winner(mid) == current else (lo, mid)
        segments.append(Segment(start, lo, current))
        start, current = hi, winner(hi)
    segments.append(Segment(start, grid[-1], current))
    return tuple(segments)
