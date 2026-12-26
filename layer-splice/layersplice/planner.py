"""LayerSplice Viterbi auto-planner.

Stages are (layer, component) pairs in execution order. For every stage i and
engine e the planner needs a measured run latency lat[i][e], a pairwise switch
cost T(e2 -> e) over the SHM mailbox, and a parity verdict P[i][e] from the
activation parity gate. It solves

    dp[i][e] = min_{e2} ( dp[i-1][e2] + T(e2 -> e) ) + lat[i][e]

and emits the argmin assignment only when it beats the best single-engine total.
"""

from __future__ import annotations

import array
import json
import math
import struct
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

COS_TOL = {1: 1e-3, 2: 1e-2, 3: 1e-6}  # fp16, bf16, fp32
MAX_ULP = 4


@dataclass(frozen=True)
class Stage:
    layer: int
    component: str  # attention | ffn | moe | lm_head | ...

    @property
    def key(self) -> str:
        return f"L{self.layer}:{self.component}"


@dataclass(frozen=True)
class PlanResult:
    assignment: list[str]  # engine name per stage
    total_us: float
    best_single_us: float
    best_single_engine: str
    stages: list[Stage]
    switched: bool


def _decode_f32(a: memoryview, dtype: int) -> array.array:
    """Decode raw activation bytes to fp32 values for the parity gate.

    array.array has no 'e' (fp16) or bf16 typecode; fp16 decodes via struct
    'e' format, bf16 expands to fp32 by zero-padding the low 16 bits.
    """
    raw = bytes(a)
    if dtype == 3:
        return array.array("f", raw)
    n = len(raw) // 2
    if dtype == 1:  # fp16
        return array.array("f", struct.unpack(f"<{n}e", raw))
    if dtype == 2:  # bf16 -> fp32
        halves = struct.unpack(f"<{n}H", raw)
        return array.array(
            "f", b"".join(struct.pack("<I", h << 16) for h in halves)
        )
    raise ValueError(f"unknown dtype code {dtype}")


def _cosine_v(va, vb) -> float:
    dot = sum(x * y for x, y in zip(va, vb))
    na = math.sqrt(sum(x * x for x in va))
    nb = math.sqrt(sum(x * x for x in vb))
    return dot / (na * nb) if na and nb else 0.0


def _cosine(a: memoryview, b: memoryview, dtype: int) -> float:
    return _cosine_v(_decode_f32(a, dtype), _decode_f32(b, dtype))


def _ulp_diff_v(va, vb) -> int:
    worst = 0
    for x, y in zip(va, vb):
        xi = struct.unpack("<i", struct.pack("<f", x))[0]
        yi = struct.unpack("<i", struct.pack("<f", y))[0]
        xi = ~xi & 0x7FFFFFFF if xi < 0 else xi | -0x80000000
        yi = ~yi & 0x7FFFFFFF if yi < 0 else yi | -0x80000000
        worst = max(worst, abs(xi - yi))
    return worst


def _ulp_diff(a: memoryview, b: memoryview, dtype: int) -> int:
    if dtype != 3:
        return 0  # ULP gate is fp32-only; fp16/bf16 go through cosine
    return _ulp_diff_v(_decode_f32(a, dtype), _decode_f32(b, dtype))


@cache
def _numpy_parity_backend():
    # Plan-only installs can stay dependency-free. Import NumPy lazily so
    # the rest of the planner does not pay its startup cost.
    if sys.byteorder != "little":
        return None
    try:
        from .parity_fast import parity_ok_fast
    except ModuleNotFoundError as exc:
        if exc.name != "numpy":
            raise
        return None
    return parity_ok_fast


def parity_ok(reference: memoryview, got: memoryview, dtype: int) -> bool:
    """Cosine + norm gate for fp16/bf16, cosine + ULP gate for fp32.

    Cosine is scale-invariant, so a uniform magnitude error (a dropped
    scale, a missing norm gain) cannot ride through it: fp32 catches the
    same error in the ULP gate, and fp16/bf16 catch it in the norms,
    which must agree within the same per-dtype tolerance.
    NaN/Inf activations never pass: non-finite inputs are rejected outright,
    and the cosine comparison is written so a NaN result fails the gate
    (NaN >= t is False). NumPy, when installed, accelerates the same gate.
    """
    backend = _numpy_parity_backend()
    if backend is not None:
        return backend(reference, got, dtype)
    return _parity_ok_scalar(reference, got, dtype)


def _parity_ok_scalar(reference: memoryview, got: memoryview, dtype: int) -> bool:
    """Reference implementation and fallback for the NumPy gate."""
    if len(reference) != len(got):
        return False
    va, vb = _decode_f32(reference, dtype), _decode_f32(got, dtype)
    for v in (va, vb):
        for x in v:
            if not math.isfinite(x):
                return False
    na = math.sqrt(sum(x * x for x in va))
    nb = math.sqrt(sum(x * x for x in vb))
    dot = sum(x * y for x, y in zip(va, vb))
    cos = dot / (na * nb) if na and nb else 0.0
    if not cos >= 1.0 - COS_TOL[dtype]:
        return False
    if dtype == 3:
        return _ulp_diff_v(va, vb) <= MAX_ULP
    return abs(na - nb) <= COS_TOL[dtype] * max(na, nb)


def loop_colocate_groups(
    stages: list[Stage],
    loop_start: int,
    loop_end: int,
    loop_count: int,
) -> list[tuple[int, ...]]:
    """Stage-index groups that must share one engine for a looped trunk.

    The expanded block [loop_start, loop_end + (count-1)*B) re-runs each
    physical layer `count` times: pass p of physical layer j lands at
    expanded index j + p*B (B = loop_end - loop_start). Every stage any
    pass of a physical layer produces — every component — joins that
    layer's group, so the planner cannot strand the layer's expert bank
    across nodes (the cross-node thrash co-location exists to prevent).
    """
    B = loop_end - loop_start
    if loop_count < 2 or B <= 0:
        return []
    hi = loop_end + (loop_count - 1) * B
    groups: dict[int, list[int]] = {}
    for i, s in enumerate(stages):
        if loop_start <= s.layer < hi:
            groups.setdefault(loop_start + (s.layer - loop_start) % B,
                              []).append(i)
    return sorted(tuple(v) for v in groups.values() if len(v) > 1)


def solve(
    stages: list[Stage],
    engines: list[str],
    lat_us: dict[tuple[int, str], float],
    switch_us: dict[tuple[str, str], float],
    parity: dict[tuple[int, str], bool],
    colocate: list[tuple[int, ...]] | None = None,
) -> PlanResult:
    """Viterbi DP over stages x engines. lat_us/parity keyed (stage_idx, engine).

    `colocate`: stage-index groups forced onto one engine — every looped
    pass of a physical MoE layer, typically built by
    `loop_colocate_groups`. Groups must tile one contiguous periodic
    region (each group = one contiguous run of stages per pass, at the
    same offsets in every pass); anything else has no cheap exact answer
    and is refused rather than approximated.
    """
    colocate = [tuple(sorted(g)) for g in (colocate or ()) if len(tuple(g)) > 1]
    if colocate:
        return _solve_colocated(stages, engines, lat_us, switch_us, parity, colocate)
    if not stages or not engines:
        raise ValueError("need at least one stage and one engine")
    inf = math.inf
    dp: list[dict[str, float]] = []
    back: list[dict[str, str]] = []
    for i, _st in enumerate(stages):
        row: dict[str, float] = {}
        backrow: dict[str, str] = {}
        for e in engines:
            if not parity.get((i, e), False):
                row[e] = inf
                continue
            own = lat_us.get((i, e), inf)
            if not (math.isfinite(own) and own >= 0):
                # a parity-passing stage with no honest measured latency is
                # unpriced, not free - the colocated path and the
                # single-engine totals already treat it so
                row[e] = inf
                continue
            if i == 0:
                row[e] = own
                continue
            best_prev, best_cost = None, inf
            for e2 in engines:
                prev = dp[i - 1][e2]
                if prev == inf:
                    continue
                sw = switch_us.get((e2, e), inf)
                if not sw >= 0:
                    continue  # an unpriced or negative switch cannot be taken
                cost = prev + (0.0 if e2 == e else sw)
                if cost < best_cost:
                    best_cost, best_prev = cost, e2
            row[e] = best_cost + own
            backrow[e] = best_prev or ""
        dp.append(row)
        back.append(backrow)
    last = dp[-1]
    end_engine = min(last, key=last.get)
    if last[end_engine] == inf:
        raise RuntimeError("no feasible assignment: parity gate excluded every engine path")
    assign = [end_engine]
    for i in range(len(stages) - 1, 0, -1):
        assign.append(back[i][assign[-1]])
    assign.reverse()
    singles = {}
    for e in engines:
        lats = [lat_us.get((i, e), inf) for i in range(len(stages))]
        if (all(parity.get((i, e), False) for i in range(len(stages)))
                and all(math.isfinite(v) and v >= 0 for v in lats)):
            singles[e] = sum(lats)
    best_engine = min(singles, key=singles.get) if singles else end_engine
    best_single = singles.get(best_engine, inf)
    return PlanResult(
        assignment=assign,
        total_us=last[end_engine],
        best_single_us=best_single,
        best_single_engine=best_engine,
        stages=stages,
        switched=len(set(assign)) > 1,
    )


def _solve_colocated(
    stages: list[Stage],
    engines: list[str],
    lat_us: dict[tuple[int, str], float],
    switch_us: dict[tuple[str, str], float],
    parity: dict[tuple[int, str], bool],
    groups: list[tuple[int, ...]],
) -> PlanResult:
    """Colocated Viterbi: every stage in a group shares one engine.

    Exact when the groups tile a contiguous periodic region — the block
    [first, last] is P identical passes of T_stage consecutive stages
    where every stage belongs to a group, and each group holds one
    contiguous run of C stages per pass at the same offsets. All passes
    of a physical layer then take the same engine by construction: the
    template is the G groups in pass order and the engine choice e_t
    binds every member of group t on every pass.

    Cost model per template slot t and engine choice e_t:
      - latencies fold: L'[t][e] = sum over group t's members lat[i][e]
        (e is feasible only if parity holds on EVERY member)
      - intra-run transitions are free (one engine per group); the
        G-1 run boundaries price P * T(e_t -> e_{t+1}) each
      - pass boundaries (wrap): (P-1) * T(e_{G-1} -> e_0)
      - free prefix/suffix runs enter/exit once at the block boundary
    The template chain is cyclic, so endpoints (e_0, e_{G-1}) are
    enumerated (K^2) and the interior solved by chain DP per pair.

    P and T_stage are read off the groups: every group has S = P*C
    members, so each divisor P>=2 of S is a candidate pass count; the
    smallest P whose per-pass member runs are contiguous and periodic is
    the honest fold (larger T_stage, i.e. every observed run boundary is
    priced — a smaller T would underprice boundaries the coarser period
    cannot see).
    """
    inf = math.inf
    if not stages or not engines:
        raise ValueError("need at least one stage and one engine")
    # group_of must agree with the slots-order template index: sort the
    # groups the same way slots is built, or caller-supplied min-unordered
    # groups silently invert the assignment (PR #281 review round).
    groups = sorted(groups, key=min)
    group_of: dict[int, int] = {}
    for gi, g in enumerate(groups):
        for i in g:
            if not 0 <= i < len(stages):
                raise ValueError(f"colocate group stage index {i} out of range")
            if i in group_of:
                raise ValueError(f"stage {i} appears in two colocate groups")
            group_of[i] = gi
    members = sorted(group_of)
    first, last = members[0], members[-1]
    span = last - first + 1
    sizes = {len(g) for g in groups}
    slots = sorted(groups, key=min)  # pass order: run position == min member
    if (len(sizes) != 1 or members != list(range(first, last + 1))
            or span != len(groups) * sizes.pop()):
        raise ValueError(
            "colocate groups must tile one contiguous periodic region: "
            "every stage inside it belongs to a group and all groups are "
            "the same size")
    size = len(slots[0])
    T_stage = P = 0
    for cand_p in sorted(p for p in range(2, size + 1) if size % p == 0
                         and span % p == 0):
        cand_t = span // cand_p
        per_pass = size // cand_p

        def run(g, _t=cand_t):
            off = [i - first for i in g if i < first + _t]
            base = off[0] if off else -1
            return off == list(range(base, base + per_pass))

        if all(run(g) for g in groups) and all(
                group_of[first + t + p * cand_t] == group_of[first + t]
                for t in range(cand_t) for p in range(1, cand_p)):
            T_stage, P = cand_t, cand_p
            break
    if not T_stage:
        raise ValueError(
            "colocate groups must tile one contiguous periodic region: "
            "the block must fold into P>=2 identical passes where every "
            "group holds one contiguous run of stages per pass at the "
            "same offsets")

    def chain(idxs: list[int], init: dict[str, float]):
        """Forward DP over stage indices; init[e] = arrival cost onto
        idxs[0] under engine e (transition-in already priced)."""
        rows: list[dict[str, float]] = []
        backs: list[dict[str, str]] = []
        for pos, i in enumerate(idxs):
            row: dict[str, float] = {}
            brow: dict[str, str] = {}
            for e in engines:
                own = lat_us.get((i, e), inf)
                if not (parity.get((i, e), False)
                        and math.isfinite(own) and own >= 0):
                    row[e] = inf
                    continue
                if pos == 0:
                    row[e] = own + init.get(e, inf)
                    continue
                best, best_prev = inf, ""
                for e2, prev in rows[-1].items():
                    if prev == inf:
                        continue
                    sw = switch_us.get((e2, e), inf)
                    if not sw >= 0:
                        continue
                    cand = prev + (0.0 if e2 == e else sw)
                    if cand < best:
                        best, best_prev = cand, e2
                if best_prev:
                    row[e] = best + own
                    brow[e] = best_prev
                else:
                    row[e] = inf
            rows.append(row)
            backs.append(brow)
        return rows, backs

    # per-slot effective latency: all of a group's members take its engine,
    # so the slot folds every member on every pass (feasible iff parity on all)
    G = len(slots)
    lat_t = {}
    for t in range(G):
        for e in engines:
            vals = [lat_us.get((i, e), inf) for i in slots[t]]
            lat_t[(t, e)] = (
                sum(vals)
                if all(parity.get((i, e), False) for i in slots[t])
                and all(math.isfinite(v) and v >= 0 for v in vals)
                else inf)

    prefix_idx = list(range(first))
    pre_rows, pre_backs = chain(prefix_idx, {e: 0.0 for e in engines})
    suffix_idx = list(range(last + 1, len(stages)))

    def entry_cost(e0: str) -> tuple[float, str]:
        """Min cost of the free prefix plus the transition onto e0."""
        if not prefix_idx:
            return 0.0, ""
        best, src = inf, ""
        for ep, prev in pre_rows[-1].items():
            if prev == inf:
                continue
            sw = switch_us.get((ep, e0), inf)
            if not sw >= 0:
                continue
            cand = prev + (0.0 if ep == e0 else sw)
            if cand < best:
                best, src = cand, ep
        return best, src

    best_total, pick = inf, None
    for e0 in engines:
        if lat_t[(0, e0)] == inf:
            continue
        ent, pre_engine = entry_cost(e0)
        if ent == inf:
            continue
        for eL in engines:
            if lat_t[(G - 1, eL)] == inf or (G == 1 and eL != e0):
                continue
            # interior template chain: t=0 pinned e0, t=G-1 pinned eL,
            # intra-pass run boundaries weighted by P
            trows: list[dict[str, float]] = [{e0: lat_t[(0, e0)]}]
            tbacks: list[dict[str, str]] = [{}]
            for t in range(1, G):
                allowed = (eL,) if t == G - 1 else engines
                row, brow = {}, {}
                for e in allowed:
                    if lat_t[(t, e)] == inf:
                        continue
                    best, bp = inf, ""
                    for e2, prev in trows[-1].items():
                        if prev == inf:
                            continue
                        sw = switch_us.get((e2, e), inf)
                        if not sw >= 0:
                            continue
                        cand = prev + (0.0 if e2 == e else P * sw)
                        if cand < best:
                            best, bp = cand, e2
                    if bp:
                        row[e] = best + lat_t[(t, e)]
                        brow[e] = bp
                trows.append(row)
                tbacks.append(brow)
            inner = trows[-1].get(eL, inf)
            if inner == inf:
                continue
            wrap_sw = 0.0 if eL == e0 else switch_us.get((eL, e0), inf)
            if not wrap_sw >= 0:
                continue
            wrap = (P - 1) * wrap_sw
            if suffix_idx:
                exit_sw = {e: 0.0 if e == eL else switch_us.get((eL, e), inf)
                           for e in engines}
                suf_rows, suf_backs = chain(
                    suffix_idx,
                    {e: s if s >= 0 else inf for e, s in exit_sw.items()})
                tail = min(suf_rows[-1].values(), default=inf)
            else:
                suf_rows, suf_backs = [], []
                tail = 0.0
            total = ent + inner + wrap + tail
            if total < best_total:
                template = [eL]
                for t in range(G - 1, 0, -1):
                    template.append(tbacks[t][template[-1]])
                template.reverse()
                suf_end = (min(suf_rows[-1], key=suf_rows[-1].get)
                           if suffix_idx else "")
                best_total, pick = total, (e0, eL, template, pre_engine,
                                          suf_rows, suf_backs, suf_end)
    if pick is None or best_total == inf:
        raise RuntimeError("no feasible colocated assignment: parity gate "
                           "excluded every engine path")
    e0, _eL, template, pre_engine, suf_rows, suf_backs, suf_end = pick
    assign = [""] * len(stages)
    for i in range(first, last + 1):
        assign[i] = template[group_of[i]]
    # prefix backtrack
    e = pre_engine
    for i in range(first - 1, -1, -1):
        assign[i] = e
        e = pre_backs[i].get(e)  # stage 0 has no predecessor
    # suffix backtrack
    e = suf_end
    for i in range(len(stages) - 1, last, -1):
        assign[i] = e
        e = suf_backs[i - last - 1].get(e)
    singles = {}
    for e in engines:
        lats = [lat_us.get((i, e), inf) for i in range(len(stages))]
        if (all(parity.get((i, e), False) for i in range(len(stages)))
                and all(math.isfinite(v) and v >= 0 for v in lats)):
            singles[e] = sum(lats)
    best_engine = min(singles, key=singles.get) if singles else e0
    best_single = singles.get(best_engine, inf)
    return PlanResult(
        assignment=assign,
        total_us=best_total,
        best_single_us=best_single,
        best_single_engine=best_engine,
        stages=stages,
        switched=len(set(assign)) > 1,
    )


def plan_stages(cost, n_layers, handoff_ms=0.05, max_stages=None):
    """Viterbi DP over half-layer positions for contiguous sub-layer splits.

    Positions are half-layer indices in [0, 2*n_layers]: even positions are
    post-layer residual-stream boundaries, odd positions are post-attention
    boundaries. A stage is (engine, start, end) covering whole attn/mlp
    segments; handoff cost applies when consecutive stages run on different
    engines. A positive max_stages caps the number of contiguous engine runs;
    None and 0 leave it uncapped.

    cost: {engine_id: {"attn": [ms]*n_layers, "mlp": [ms]*n_layers}}
    Returns {"stages": [{engine, start, end, ms, parts, layers}], "pred_ms",
             "single": {engine, ms}, "split_wins"}.
    """
    engines = list(cost)
    n_positions = 2 * n_layers
    if not engines:
        return {"error": "no plan"}

    inf = float("inf")
    parts = ("attn", "mlp")

    def latency(engine, pos):
        return cost[engine][parts[pos % 2]][pos // 2]

    # The next transition depends on the last engine (handoff) and, under
    # a cap, stages used. A cheaper prefix may have exhausted its budget.
    # Extending a stage on the same engine consumes no additional stage.
    states = {(None, 0): (0.0, 0)}
    backs = []
    for pos in range(n_positions):
        totals, back = {}, {}
        for engine in engines:
            work = latency(engine, pos)
            for prev, (total, used) in states.items():
                starts_stage = not used or prev[0] != engine
                if starts_stage and max_stages and used >= max_stages:
                    continue
                count = used + int(starts_stage)
                switch = handoff_ms if used and starts_stage else 0
                cand = total + work + switch
                key = (engine, count if max_stages else 0)
                score = (cand, count)  # prefer fewer stages at equal latency
                if cand < inf and score < totals.get(key, (inf, 0)):
                    totals[key], back[key] = score, prev
        if not totals:
            return {"error": "no plan"}
        states = totals
        backs.append(back)

    end_key = min(states, key=states.get)
    total, _ = states[end_key]
    assignment = []
    for back in reversed(backs):
        assignment.append(end_key[0])
        end_key = back[end_key]
    assignment.reverse()

    stages = []
    start = 0
    for end in range(1, n_positions + 1):
        engine = assignment[start]
        if end < n_positions and assignment[end] == engine:
            continue
        stages.append({
            "engine": engine,
            "start": start,
            "end": end,
            "ms": round(sum((latency(engine, i) for i in range(start, end)), 0.0), 3),
            "parts": sorted({parts[i % 2] for i in range(start, end)}),
            "layers": f"{start // 2}:{(end + 1) // 2}",
        })
        start = end

    def single_cost(engine):
        return sum(cost[engine]["attn"]) + sum(cost[engine]["mlp"])

    single = min(engines, key=single_cost)
    single_ms = single_cost(single)
    return {"stages": stages, "pred_ms": round(total, 2),
            "single": {"engine": single, "ms": round(single_ms, 2)},
            "split_wins": total < single_ms}


def plan_split(t_a, t_b, n_chunks, handoff_ms=0.05):
    """t_a, t_b: per-layer ms lists (len = n_layers) for engine A and B.

    2-stage pipelined-prefill variant: chooses the cut K minimizing
    predicted wall time for C prompt chunks. Wall is fill (chunk 1 through
    A then B) plus steady-state (C-1 chunks through the slower stage):

        wall = sA + sB + (C - 1) * max(sA, sB) + C * handoff
    """
    n = len(t_a)
    assert len(t_b) == n
    if n < 2 or n_chunks < 1:
        # fewer than two layers offers no internal cut, and no chunks
        # means nothing to schedule; both mirror plan_stages' no-plan
        return {"error": "no plan"}
    best = None
    for k in range(1, n):
        sA = sum(t_a[:k])          # A's per-chunk work
        sB = sum(t_b[k:])          # B's per-chunk work
        t = sA + sB + (n_chunks - 1) * max(sA, sB) + n_chunks * handoff_ms
        if best is None or t < best["pred_ms"]:
            best = {"cut": k, "pred_ms": round(t, 1),
                    "sA_ms": round(sA, 1), "sB_ms": round(sB, 1)}
    single_a = n_chunks * sum(t_a)
    single_b = n_chunks * sum(t_b)
    single = min(single_a, single_b)
    best["single_best_ms"] = round(single, 1)
    best["single_engine"] = "A" if single_a <= single_b else "B"
    best["split_wins"] = best["pred_ms"] < single
    return best


def emit_plan(result: PlanResult, session: str, out: Path) -> Path:
    """Write plan.json consumed by engine adapters (see ABI.md §4)."""
    stages = []
    for i, (st, eng) in enumerate(zip(result.stages, result.assignment)):
        prev_eng = result.assignment[i - 1] if i else None
        nxt_eng = result.assignment[i + 1] if i + 1 < len(result.assignment) else None
        stages.append(
            {
                "stage": i,
                "layer": st.layer,
                "component": st.component,
                "engine": eng,
                "channel_in": f"{prev_eng or 'host'}-to-{eng}-s{i}" if prev_eng != eng else None,
                "channel_out": f"{eng}-to-{nxt_eng or 'host'}-s{i+1}" if nxt_eng != eng else None,
            }
        )
    doc = {
        "abi": 1,
        "session": session,
        "total_us": result.total_us,
        "best_single": {"engine": result.best_single_engine, "total_us": result.best_single_us},
        "stages": stages,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    return out
