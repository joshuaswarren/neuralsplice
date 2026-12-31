"""Clean-room StairCut verify-width cost pricer.

Method from "StairCut: sizing speculative draft trees on a measured
verification-cost staircase" (0xBakeer, Zenodo doi:10.5281/zenodo.23045274,
CC BY 4.0). Clean-room reimplementation from the published description —
no TandemEngine (AGPL-3.0) code was read or ported.

A verify pass does not cost linearly in the number of draft rows: opening
another kernel tile is a step, so 16 rows can cost less than 8. The
router measures that staircase once (`StairTable`), then every round
prices each admissible cut of a draft candidate by expected committed
tokens per millisecond and keeps the argmax:

    (1 + min(sum(q_kept), n)) / (verify(rows) + draft + commit)

where q is each kept node's path-probability score (capped at 1 after
calibration), rows = kept nodes + the committed root row, and n the kept
node count. Admissible cuts end at 7, 15, 23 or 31 nodes — the tile
boundaries — or at the whole candidate when it is smaller. A chain
pays rollback instead of commit, weighted by its rejection chance.

Pure and deterministic: the caller supplies measurements and the
drafter's per-node scores in admission order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

# Tile-boundary node counts the published engine cuts at (8/16/24/32 rows
# including the root row a round always commits).
CUT_NODES = (7, 15, 23, 31)


@dataclass(frozen=True, slots=True)
class StairTable:
    """Measured verify pass cost as a step function of row count.

    `steps` are (max_rows, ms) pairs sorted ascending: verifying `rows`
    rows costs the entry of the smallest step that covers it. Between
    steps the measured price is flat — that is the whole point of the
    staircase.
    """

    steps: tuple[tuple[int, float], ...]

    def __post_init__(self) -> None:
        if not self.steps:
            raise ValueError("stair table needs at least one step")
        rows = [s[0] for s in self.steps]
        if rows != sorted(rows) or rows[0] < 1:
            raise ValueError("steps must be (max_rows, ms) ascending with max_rows >= 1")
        if any(s[1] < 0 for s in self.steps):
            raise ValueError("verify ms must be non-negative")

    def verify_ms(self, rows: int) -> float:
        """Price a verify pass over `rows` draft rows."""
        if rows < 1:
            raise ValueError("rows must be >= 1")
        for max_rows, ms in self.steps:
            if rows <= max_rows:
                return ms
        raise ValueError(f"{rows} rows beyond the largest measured step ({self.steps[-1][0]})")


def expected_committed(sum_q: float, kept: int) -> float:
    """Expected tokens a round commits: the certain one plus bounded q."""
    if kept < 0 or sum_q < 0:
        raise ValueError("kept and sum_q must be non-negative")
    return 1.0 + min(sum_q, float(kept))


def price_tree(rows: int, sum_q: float, kept: int, table: StairTable, draft_ms: float, commit_ms: float) -> float:
    """Expected committed tokens per millisecond for a tree candidate."""
    denominator = table.verify_ms(rows) + draft_ms + commit_ms
    if denominator <= 0:
        raise ValueError("round cost must be positive")
    return expected_committed(sum_q, kept) / denominator


def price_chain(
    rows: int, sum_q: float, kept: int, table: StairTable, draft_ms: float, rollback_ms: float, reject_prob: float
) -> float:
    """Chain pricing: rollback replaces commit, paid on rejection only."""
    if not 0.0 <= reject_prob <= 1.0:
        raise ValueError("reject_prob must be a probability")
    denominator = table.verify_ms(rows) + draft_ms + rollback_ms * reject_prob
    if denominator <= 0:
        raise ValueError("round cost must be positive")
    return expected_committed(sum_q, kept) / denominator


def cut_ends(candidate_nodes: int) -> tuple[int, ...]:
    """Admissible cut ends for a candidate of `candidate_nodes` nodes."""
    if candidate_nodes < 1:
        raise ValueError("candidate must hold at least one node")
    ends = [n for n in CUT_NODES if n < candidate_nodes]
    ends.append(candidate_nodes)
    return tuple(ends)


@dataclass(frozen=True, slots=True)
class Cut:
    kept: int  # nodes kept (first `kept` in admission order)
    rows: int  # verify rows = kept + 1
    sum_q: float
    tokens_per_ms: float


_STOP_DRAFT_ACTIONS = frozenset({"DISABLE_SPEC", "STAIRCUT_EARLY_EXIT", "FAILOVER_FLAGSHIP"})


def _recovery_stops_drafting(recovery: Any | None) -> bool:
    if recovery is None:
        return False
    action = getattr(recovery, "action", None)
    name = getattr(action, "name", action)
    if name in _STOP_DRAFT_ACTIONS:
        return True
    to_flags = getattr(recovery, "to_advisory_flags", None)
    if callable(to_flags):
        flags = to_flags()
        return bool(flags.get("disable_spec") or flags.get("staircut_early_exit") or flags.get("failover_flagship"))
    return False


def best_cut(
    admission_q: tuple[float, ...] | list[float],
    table: StairTable,
    draft_ms: float,
    commit_ms: float,
    *,
    recovery: Any | None = None,
) -> Cut:
    """Pick the tile-boundary cut with the best expected tokens per ms.

    `admission_q` holds the kept-node path probabilities in the drafter's
    admission order (ancestors already folded in by the caller). Ties go
    to the cheapest cut — smaller verify, same yield.
    """
    if not admission_q:
        raise ValueError("candidate must hold at least one node")
    if any((not math.isfinite(q)) or q < 0 or q > 1 for q in admission_q):
        raise ValueError("node q must lie in [0, 1]")
    if _recovery_stops_drafting(recovery):
        effective_draft_ms = 0.0 if table.verify_ms(1) + commit_ms > 0 else draft_ms
        return Cut(0, 1, 0.0, price_tree(1, 0.0, 0, table, effective_draft_ms, commit_ms))
    prefix = [0.0]
    for q in admission_q:
        prefix.append(prefix[-1] + q)
    best: Cut | None = None
    for kept in cut_ends(len(admission_q)):
        score = price_tree(kept + 1, prefix[kept], kept, table, draft_ms, commit_ms)
        if best is None or score > best.tokens_per_ms:
            best = Cut(kept, kept + 1, prefix[kept], score)
    assert best is not None
    return best


@dataclass(slots=True)
class QCalibration:
    """Online scale for drafter q values, learned from realized commits.

    `c` is the EMA of realized committed / predicted committed, applied as
    min(1, q * c) so an overconfident drafter is priced down and q never
    exceeds 1. `floor` keeps a young drafter from being priced to zero
    before it has samples.
    """

    alpha: float = 0.1
    floor: float = 0.0
    c: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.c) or not math.isfinite(self.floor):
            raise ValueError("c and floor must be finite")
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("alpha must lie in (0, 1]")
        if self.floor < 0.0 or self.floor > 1.0:
            raise ValueError("floor must lie in [0, 1]")

    def scaled(self, q: float) -> float:
        # min() treats NaN as "no change", so a NaN drafter score would come
        # out as a perfect 1.0 admission score - reject it by name instead.
        if not math.isfinite(q):
            raise ValueError(f"node q must be finite, got {q!r}")
        return min(1.0, q * max(self.c, self.floor))

    def update(self, predicted_committed: float, realized_committed: float) -> float:
        """Fold one round's outcome into the scale; returns the new c."""
        # NaN slips every <= / < comparison, and min(1.0, x/nan) returns 1.0,
        # so an unguarded NaN prediction would drift the scale UP instead of
        # being refused.
        if not math.isfinite(predicted_committed) or not math.isfinite(realized_committed):
            raise ValueError("predicted and realized must be finite")
        if predicted_committed <= 0 or realized_committed < 0:
            raise ValueError("predicted must be positive, realized non-negative")
        measured = min(1.0, realized_committed / predicted_committed)
        self.c += self.alpha * (measured - self.c)
        return self.c
