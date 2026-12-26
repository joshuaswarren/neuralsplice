"""Exact greedy and Leviathan/Chen rejection-sampling verification.

Every function here is a pure function of its inputs plus an injected
uniform stream, so the test suite is deterministic: no statistical
flakiness, replayable verdicts.

Losslessness statement implemented below (see README for the proof
sketch): with the draft's committed distribution q (delta in greedy
mode, renormalized top-k in sampled mode) and the target's distribution
p available at the verifier, the composed output distribution equals
the target's, token for token, whatever q is.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence

from .protocol import NO_TOKEN, ProtocolError, VerifyVerdict, VocabFingerprint

Uniform = Callable[[], float]  # draws in [0, 1)


def verify_greedy(
    step_id: int,
    vocab: VocabFingerprint,
    target_argmax: Sequence[int],
    draft_tokens: Sequence[int],
    position_topk: Sequence[Sequence[tuple[int, float]]] | None = None,
) -> VerifyVerdict:
    """Greedy verification: accept the common prefix; emit the target's
    argmax at the first disagreement (or one extra target token when the
    whole draft agrees). Token-exact vs. running the target alone,
    provided both engines' argmaxes agree — which is exactly the
    cross-engine parity contract this fabric gates on.
    """

    if len(target_argmax) < len(draft_tokens) + 1:
        raise ProtocolError(
            "greedy verify needs the target argmax for every drafted position plus one bonus position"
        )
    if position_topk is not None and len(position_topk) != len(draft_tokens) + 1:
        raise ProtocolError("position_topk must cover every drafted position plus the bonus")
    n_accept = 0
    for drafted, target in zip(draft_tokens, target_argmax):
        if drafted != target:
            break
        n_accept += 1
    topk = tuple(tuple(t) for t in position_topk) if position_topk is not None else None
    if n_accept == len(draft_tokens):
        return VerifyVerdict(
            step_id=step_id, vocab=vocab, n_accept=n_accept, bonus_token=target_argmax[n_accept],
            position_topk=topk,
        )
    return VerifyVerdict(
        step_id=step_id,
        vocab=vocab,
        n_accept=n_accept,
        bonus_token=target_argmax[n_accept],
        resample_token=NO_TOKEN,
        position_topk=topk,
    )


def _sorted_dist(dist: Mapping[int, float]) -> dict[int, float]:
    """Deterministic iteration order: sort by token id, drop zeros."""

    return {t: dist[t] for t in sorted(dist) if dist[t] > 0.0}


def sample_from(dist: Mapping[int, float], u: float) -> int:
    """Inverse-CDF draw with a fixed token-id iteration order.

    One ascending pass over the keys: the old code built a sorted dict
    of the positive entries, walked it, and rebuilt it a second time
    for the fall-through answer. Same order, same subtraction sequence;
    `tail` is the last positive-prob token the first pass saw."""

    if not dist:
        raise ProtocolError("cannot sample from an empty distribution")
    remaining = u
    tail: int | None = None
    for token in sorted(dist):
        prob = dist[token]
        if prob <= 0.0:
            continue
        tail = token
        remaining -= prob
        if remaining < 0.0:
            return token
    if tail is None:
        # every entry was non-positive: the old reversed() over an empty
        # view raised StopIteration -- same refusal, named
        raise ProtocolError("cannot sample from a distribution with no positive probability")
    return tail


def _residual_weights(p_target: Mapping[int, float], q: Mapping[int, float]) -> dict[int, float]:
    return {
        token: weight
        for token, p in p_target.items()
        if (weight := p - q.get(token, 0.0)) > 0.0
    }


def residual_dist(p_target: Mapping[int, float], q: Mapping[int, float]) -> dict[int, float]:
    """norm(max(p - q, 0)); the exact Leviathan/Chen correction."""
    residual = _residual_weights(p_target, q)
    total = math.fsum(residual.values())
    if total <= 0.0:
        # q covered p entirely at this position: the acceptance test
        # would have accepted deterministically, so reaching here means
        # floating-point exhaustion; fall back to p itself.
        return _sorted_dist(p_target)
    return {t: v / total for t, v in residual.items()}


def _sample_residual(p_target: Mapping[int, float], q: Mapping[int, float], rng: Uniform) -> int:
    """Normalize as we draw, preserving the rounded division at each CDF step."""
    residual = _residual_weights(p_target, q)
    total = math.fsum(residual.values())
    if total <= 0.0:
        return sample_from(_sorted_dist(p_target), rng())

    remaining = rng()
    tail = None
    for token in sorted(residual):
        prob = residual[token] / total
        if prob <= 0.0:
            continue
        remaining -= prob
        if remaining < 0.0:
            return token
        tail = token
    if tail is None:
        raise ProtocolError("cannot sample from a distribution with no positive probability")
    return tail


def verify_sampled(
    step_id: int,
    vocab: VocabFingerprint,
    target_dists: Sequence[Mapping[int, float]],
    draft_tokens: Sequence[int],
    draft_q: Iterable[Mapping[int, float]],
    rng: Uniform,
) -> VerifyVerdict:
    """Leviathan/Chen rejection sampling with a committed draft q.

    target_dists[i] is the target's FULL distribution at drafted
    position i (linear probabilities). draft_q yields committed draft
    rows from the wire and is consumed only through the first rejection.
    On rejection the replacement token is drawn from norm(max(p - q, 0)).

    One draw per position: acceptance test uses a fresh uniform; the
    resample uses a second uniform only when a rejection happens. All
    randomness is injected, so a seeded uniform sequence replays the
    whole step bit-for-bit.
    """

    if len(target_dists) < len(draft_tokens) + 1:
        raise ProtocolError(
            "sampled verify needs the target distribution at every drafted position plus one bonus position"
        )
    n_accept = 0
    for i, (token, q) in enumerate(zip(draft_tokens, draft_q)):
        p_t = target_dists[i].get(token, 0.0)
        q_t = q.get(token)
        if q_t is None or q_t <= 0.0:
            raise ProtocolError(
                f"drafted token {token} has no committed probability at position {i}"
            )
        if rng() * q_t < p_t:
            n_accept += 1
            continue
        replacement = _sample_residual(target_dists[i], q, rng)
        # No bonus on rejection: the target's position-(i+1) logits
        # depend on the draft token we just replaced, so only the
        # residual draw at position i is valid.
        return VerifyVerdict(
            step_id=step_id,
            vocab=vocab,
            n_accept=n_accept,
            bonus_token=NO_TOKEN,
            resample_token=replacement,
            resample_logprob=math.log(max(target_dists[i].get(replacement, 0.0), 1e-300)),
        )
    return VerifyVerdict(
        step_id=step_id, vocab=vocab, n_accept=n_accept, bonus_token=sample_from(target_dists[n_accept], rng())
    )


def emitted_tokens(
    draft_tokens: Sequence[int], verdict: VerifyVerdict
) -> tuple[int, ...]:
    """Flatten a verdict into the tokens the composed stream emits."""

    kept = list(draft_tokens[: verdict.n_accept])
    if verdict.resample_token != NO_TOKEN:
        kept.append(verdict.resample_token)
    if verdict.bonus_token != NO_TOKEN:
        kept.append(verdict.bonus_token)
    return tuple(kept)


def acceptance_rate(verdicts: Sequence[VerifyVerdict], draft_depth: int) -> float:
    """Mean fraction of drafted tokens the verifier kept."""

    if not verdicts:
        return 0.0
    return sum(v.n_accept for v in verdicts) / (len(verdicts) * draft_depth)


def price_two_branch(
    target_argmax: Sequence[int],
    branch_a: Sequence[int],
    branch_b: Sequence[int],
) -> int:
    """Astra #8 oracle pricer: given the target's greedy rows, return 0 or 1 —
    which of two same-anchor draft branches commits more tokens (matched
    prefix + the one bonus token every branch earns). Ties go to A. Pure:
    no sampling, so the choice is deterministic and lossless."""

    def committed(branch: Sequence[int]) -> int:
        n = 0
        for drafted, target in zip(branch, target_argmax):
            if drafted != target:
                break
            n += 1
        return n + 1

    return 0 if committed(branch_a) >= committed(branch_b) else 1
