"""Opt-in receiver-aware KV handoff between agents that run the same model (arXiv:2612.37607).

A receiver splices a sender's message KV into its own prompt and runs the text
after the message once. One token of that pass, the probe, scores every spliced
entry. (The paper probes the first token after the message. Which token is better
depended on the prompt layout in receipts/2026-12-23-attune-handoff.)
  recompute score: mean attention a_i, over layers and query heads;
  retention score: a_i / (1 - a_i) * ||v_i - o||, how far that head's output o
  moves when entry i alone is removed (CAOTE). No trained scorer.
The engine recomputes the top `recompute` share with the whole message visible,
then may drop entries outside `retain`. This module plans; the engine runs.

The result is approximate. The paper reports up to 3.56 points lower accuracy
than a full prefill, and the receipt lost right answers when the question came
after the message. `refusal` therefore denies unless the caller allows
approximate output, and an exact parity receipt cannot stand for it.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from .desc import Descriptor
from .wire import payload_bytes

FULL_ATTENTION = "full"  # Descriptor.extra["attention"]: every KV layer is softmax attention over the whole cache
TERMS = ("transport_s", "splice_s", "probe_s", "score_s", "recompute_s", "compact_s")
_SAME = ("model_id", "n_layer", "n_head_kv", "head_dim", "head_dim_v", "rope_style", "rope_theta", "k", "v")
_HASH = re.compile(r"[0-9a-f]{64}")
_EPS = 1e-6
_ENTRY_TILE = 2048


@dataclass(frozen=True, slots=True)
class Plan:
    """Message-relative token indices, ascending. `recompute` is a subset of `retain`."""

    recompute: tuple[int, ...]
    retain: tuple[int, ...]
    n_message: int

    @property
    def evict(self) -> tuple[int, ...]:
        kept = set(self.retain)
        return tuple(i for i in range(self.n_message) if i not in kept)


def refusal(
    sender: Descriptor,
    receiver: Descriptor,
    *,
    sender_weights: str,
    receiver_weights: str,
    allow_approximate: bool = False,
) -> str | None:
    """None means this pair may splice. Any string is a refusal: run the full prefill."""
    if allow_approximate is not True:
        return "approximate handoff is off"
    if not _HASH.fullmatch(sender_weights) or not _HASH.fullmatch(receiver_weights):
        return "weight identity is not a content hash"
    if sender_weights != receiver_weights:
        return "effective weights differ"
    for name in _SAME:
        if getattr(sender, name) != getattr(receiver, name):
            return f"{name} differs"
    for side in (sender, receiver):
        if side.state_layers or side.state_shapes or side.kv_layers not in ([], list(range(side.n_layer))):
            return "hybrid model: a recurrent layer has no per-token state to splice"
        if side.layer_formats:
            return "per-layer format override"
        # Latent (MLA) and sliding-window layers look like plain KV here, so the engine must say what it has.
        if side.extra.get("attention") != FULL_ATTENTION:
            return "engine did not declare full attention on every layer"
    return None


def relocate(k: np.ndarray, delta: int | np.ndarray, inv_freq: np.ndarray, rope_style: str) -> np.ndarray:
    """Move cached post-RoPE keys [H, T, D] by `delta` positions: Rot(p + delta) Rot(p)^-1 k.

    `inv_freq` comes from the model, since the descriptor does not carry RoPE scaling.
    """
    d = k.shape[-1]
    if d % 2 or inv_freq.shape != (d // 2,):
        raise ValueError("inv_freq must hold one frequency per rotated pair")
    if rope_style == "split_half":
        a, b = k[..., : d // 2], k[..., d // 2 :]
    elif rope_style == "interleaved":
        a, b = k[..., ::2], k[..., 1::2]
    else:
        raise ValueError(f"unknown RoPE style {rope_style!r}")
    angle = np.asarray(delta, dtype=np.float64).reshape(-1, 1) * inv_freq
    cos, sin = np.cos(angle).astype(k.dtype), np.sin(angle).astype(k.dtype)
    out = np.empty_like(k)
    ra, rb = a * cos - b * sin, a * sin + b * cos
    if rope_style == "split_half":
        out[..., : d // 2], out[..., d // 2 :] = ra, rb
    else:
        out[..., ::2], out[..., 1::2] = ra, rb
    return out


def removal_scores(attention: np.ndarray, values: np.ndarray,
                   entries: np.ndarray | None = None) -> np.ndarray:
    """||o - o without entry i|| per query head and entry: [H_q, E] for attention [H_q, N], values [H_kv, N, D].

    Dropping entry i renormalises the softmax by 1 / (1 - a_i), so o moves by a_i / (1 - a_i) * (o - v_i).
    `entries` restricts the scored columns to those message indices; None scores the whole cache, [H_q, N].
    """
    hq, n = attention.shape
    if values.ndim != 3 or values.shape[1] != n or hq % values.shape[0]:
        raise ValueError("values must be [H_kv, N, D] with H_kv dividing the query heads")
    group = hq // values.shape[0]
    a64 = attention.astype(np.float64)
    v64 = values.astype(np.float64)
    sel = None if entries is None else np.asarray(entries)
    a_sel = a64 if sel is None else a64[:, sel]
    inv = a_sel / np.maximum(1 - a_sel, _EPS)
    out = np.empty((hq, a_sel.shape[1]), dtype=np.float64)
    # Entry tiles keep the [group, tile, D] temporaries cache-resident when
    # the message spans the whole cache; the math per element is unchanged.
    tile = _ENTRY_TILE
    for g in range(values.shape[0]):
        sl = slice(g * group, (g + 1) * group)
        o = a64[sl] @ v64[g]                        # [group, D]: one GEMM per KV head, not per query head
        v_sel = v64[g] if sel is None else v64[g][sel]
        for c0 in range(0, v_sel.shape[0], tile):
            c1 = min(c0 + tile, v_sel.shape[0])
            diff = v_sel[None, c0:c1, :] - o[:, None, :]    # [group, tile, D]
            out[sl, c0:c1] = inv[sl, c0:c1] * np.linalg.norm(diff, axis=-1)
    return out


def score(layers: Iterable[tuple[np.ndarray, np.ndarray]], message: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(recompute, retention) score of each message entry, averaged over all layers and query heads.

    `layers` yields the probe's (attention, values) over its whole visible cache, itself included;
    `message` indexes the spliced entries. Attention over part of the cache would give a wrong o, so it is refused.
    """
    idx = np.asarray(message)
    if idx.ndim != 1 or not idx.size or idx.dtype.kind not in "iu" or np.any(np.diff(idx) <= 0) or idx[0] < 0:
        raise ValueError("message must list ascending cache indices")
    recompute, retention, heads = np.zeros(idx.size), np.zeros(idx.size), 0
    for attention, values in layers:
        if attention.ndim != 2 or idx[-1] >= attention.shape[1]:
            raise ValueError("attention must be [H_q, N] and cover the message")
        if not np.allclose(attention.sum(axis=1, dtype=np.float64), 1, atol=1e-2):
            raise ValueError("attention rows must sum to 1: pass the probe's whole visible cache")
        recompute += attention[:, idx].sum(axis=0, dtype=np.float64)
        retention += removal_scores(attention, values, idx).sum(axis=0)
        heads += attention.shape[0]
    if not heads or not (np.isfinite(recompute).all() and np.isfinite(retention).all()):
        raise ValueError("scores must cover at least one layer and be finite")
    return recompute / heads, retention / heads


def plan(
    recompute_score: np.ndarray, retention_score: np.ndarray, *, recompute: float = 0.1, retain: float = 1.0
) -> Plan:
    """Pick entries by score; the earlier entry wins a tie.

    `retain` defaults to 1.0. Dropping entries only saves memory, and in receipts/2026-12-23-attune-handoff the
    retention score chose no better than chance.
    """
    n = len(recompute_score)
    if not n or len(retention_score) != n:
        raise ValueError("expected one score of each kind per message entry")
    if not (0 <= recompute <= 1 and 0 < retain <= 1):
        raise ValueError("recompute must be in [0, 1] and retain in (0, 1]")

    def top(scores: np.ndarray, share: float) -> set[int]:
        return set(np.argsort(-np.asarray(scores), kind="stable")[: math.ceil(share * n)].tolist())

    chosen = top(recompute_score, recompute)
    return Plan(tuple(sorted(chosen)), tuple(sorted(top(retention_score, retain) | chosen)), n)


def cost_refusal(measured: Mapping[str, float], dense_s: float) -> str | None:
    """None when every measured term together is strictly under the full prefill. A missing term refuses.

    Use transport_s = 0 only for engines that share memory. A tie goes to the exact prefill.
    """
    for name, value in [*((t, measured.get(t)) for t in TERMS), ("dense_s", dense_s)]:
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            return f"no measured {name}"
    total = sum(measured[t] for t in TERMS)
    return None if total < dense_s else f"handoff {total:.6g} s does not beat the full prefill {dense_s:.6g} s"


def message_bytes(desc: Descriptor, n_message: int, n_retain: int) -> tuple[int, int]:
    """(peak, retained) bytes of message KV. Recompute needs the whole message; compaction copies what it keeps."""
    if not 0 < n_retain <= n_message:
        raise ValueError("expected 0 < n_retain <= n_message")

    def size(tokens: int) -> int:
        return sum(
            payload_bytes(desc.layer_format(which, layer), desc.n_head_kv, tokens, dim)
            for layer in range(desc.n_layer)
            for which, dim in ((0, desc.head_dim), (1, desc.head_dim_v))
        )

    full, kept = size(n_message), size(n_retain)
    return (full if n_retain == n_message else full + kept), kept
