"""Planner unit tests: Viterbi DP, parity gate, plan emission."""

import array
import json
import math
import struct

import pytest

from layersplice import planner
from layersplice.planner import Stage


def _f32(vals):
    return memoryview(array.array("f", vals).tobytes())


def _stages(n_layers=2):
    return [Stage(l, c) for l in range(n_layers) for c in ("attention", "ffn")]


def _inputs(engines, stages, lat_map, sw=5.0):
    lat = {(i, e): lat_map.get((i, e), lat_map.get(("*", e), 50.0)) for i in range(len(stages)) for e in engines}
    switch = {(a, b): sw for a in engines for b in engines if a != b}
    par = {(i, e): True for i in range(len(stages)) for e in engines}
    return lat, switch, par


def test_parity_identical():
    a = _f32([1.0, -2.0, 3.0, 0.5])
    assert planner.parity_ok(a, memoryview(bytes(a)), 3)


def test_parity_cosine_catches_flip():
    a = _f32([1.0, 2.0, 3.0, 4.0])
    b = _f32([1.0, -2.0, 3.0, -4.0])
    assert not planner.parity_ok(a, b, 3)


def test_parity_ulp():
    a = _f32([1.0, 2.0, 3.0])
    # +1 ulp on fp32
    b = _f32([struct.unpack("<f", struct.pack("<I", struct.unpack("<I", struct.pack("<f", v))[0] + 1))[0] for v in (1.0, 2.0, 3.0)])
    assert planner.parity_ok(a, b, 3)
    # +100 ulp fails
    c = _f32([struct.unpack("<f", struct.pack("<I", struct.unpack("<I", struct.pack("<f", v))[0] + 100))[0] for v in (1.0, 2.0, 3.0)])
    assert not planner.parity_ok(a, c, 3)


def test_dp_picks_faster_engine_when_switch_cheap():
    stages = _stages(4)
    engines = ["slow", "fast"]
    lat, sw, par = _inputs(engines, stages, {("*", "slow"): 100.0, ("*", "fast"): 20.0})
    r = planner.solve(stages, engines, lat, sw, par)
    assert set(r.assignment) == {"fast"}
    assert r.best_single_engine == "fast"


def test_dp_no_switch_when_switch_costs_more():
    # fast wins 20/layer but switching costs 500 -> stay on slow-mid
    stages = _stages(4)
    engines = ["mid", "fast"]
    lat, sw, par = _inputs(engines, stages, {("*", "mid"): 60.0, ("*", "fast"): 40.0}, sw=500.0)
    r = planner.solve(stages, engines, lat, sw, par)
    assert r.assignment == ["fast"] * 8  # pure fast: switching never needed
    r2 = planner.solve(stages, engines, lat, sw, par)
    assert not r2.switched or r2.total_us <= r2.best_single_us


def test_dp_mixed_assignment_pays_one_switch():
    # attention: fast; ffn: mid wins. One switch each layer boundary = 3 switches of 10.
    stages = _stages(4)  # [attn0, ffn0, attn1, ffn1, ...]
    engines = ["fast", "mid"]
    lat = {}
    for i, st in enumerate(stages):
        lat[(i, "fast")] = 10.0 if st.component == "attention" else 90.0
        lat[(i, "mid")] = 80.0 if st.component == "attention" else 30.0
    switch = {(a, b): 10.0 for a in engines for b in engines if a != b}
    par = {(i, e): True for i in range(len(stages)) for e in engines}
    r = planner.solve(stages, engines, lat, switch, par)
    for i, st in enumerate(stages):
        want = "fast" if st.component == "attention" else "mid"
        assert r.assignment[i] == want
    assert r.switched
    assert r.total_us < r.best_single_us


def test_parity_excludes_engine():
    stages = _stages(2)
    engines = ["a", "broken"]
    lat, sw, par = _inputs(engines, stages, {("*", "a"): 100.0, ("*", "broken"): 1.0})
    for i in range(len(stages)):
        par[(i, "broken")] = False
    r = planner.solve(stages, engines, lat, sw, par)
    assert "broken" not in r.assignment


def test_all_parity_fail_raises():
    stages = _stages(1)
    engines = ["x"]
    lat, sw, par = _inputs(engines, stages, {("*", "x"): 5.0})
    par[(0, "x")] = par[(1, "x")] = False
    with pytest.raises(RuntimeError, match="no feasible"):
        planner.solve(stages, engines, lat, sw, par)


def test_emit_plan_writes_channels(tmp_path):
    stages = _stages(3)
    engines = ["a", "b"]
    lat = {}
    for i, st in enumerate(stages):
        lat[(i, "a")] = 10.0 if st.component == "attention" else 90.0
        lat[(i, "b")] = 80.0 if st.component == "attention" else 20.0
    sw = {(x, y): 5.0 for x in engines for y in engines if x != y}
    par = {(i, e): True for i in range(len(stages)) for e in engines}
    r = planner.solve(stages, engines, lat, sw, par)
    out = planner.emit_plan(r, "sess1", tmp_path / "plan.json")
    doc = json.loads(out.read_text())
    assert doc["abi"] == 1 and doc["session"] == "sess1"
    s0, s1 = doc["stages"][0], doc["stages"][1]
    assert s0["engine"] == "a" and s1["engine"] == "b"
    assert s1["channel_in"] == "a-to-b-s1"


def _pack(vals, fmt):
    return memoryview(struct.pack(f"<{len(vals)}{fmt}", *vals))


def test_parity_fp16_identical():
    a = _pack([0.5, -1.25, 3.0, 0.001], "e")
    assert planner.parity_ok(a, a, 1)


def test_parity_fp16_catches_flip():
    a = _pack([0.5, -1.25, 3.0, 0.001], "e")
    b = _pack([0.5, -1.25, -3.0, 0.001], "e")
    assert not planner.parity_ok(a, b, 1)


def test_parity_catches_uniform_scale():
    """Cosine is scale-invariant: a 2x activation is direction-perfect but
    magnitude-wrong (a dropped scale or norm gain). fp32 refused it via the
    ULP gate; fp16/bf16 must refuse it on the norms."""
    f = _pack([0.5, -1.25, 3.0, 0.001], "f")
    f2 = _pack([1.0, -2.5, 6.0, 0.002], "f")
    assert not planner.parity_ok(f, f2, 3)
    h = _pack([0.5, -1.25, 3.0, 0.001], "e")
    h2 = _pack([1.0, -2.5, 6.0, 0.002], "e")
    assert not planner.parity_ok(h, h2, 1)

    def bf16(vals):
        return memoryview(
            b"".join(
                struct.pack("<H", struct.unpack("<I", struct.pack("<f", v))[0] >> 16)
                for v in vals
            )
        )

    assert not planner.parity_ok(
        bf16([0.5, -1.25, 3.0, 0.001]), bf16([1.0, -2.5, 6.0, 0.002]), 2)


def test_parity_norm_perturbation_within_tol_passes():
    """A norm drift inside the dtype's own tolerance is still parity."""
    a = _pack([0.5, -1.25, 3.0, 0.001], "e")
    b = _pack([0.5004, -1.2509, 3.0015, 0.001], "e")  # ~0.05% norm off, < 1e-3
    assert planner.parity_ok(a, b, 1)


def test_parity_bf16_identical():
    import array as _arr

    def bf16(vals):
        return memoryview(
            b"".join(
                struct.pack("<H", struct.unpack("<I", struct.pack("<f", v))[0] >> 16)
                for v in vals
            )
        )

    a = bf16([1.5, -2.0, 0.25, 7.0])
    assert planner.parity_ok(a, a, 2)


def test_parity_rejects_nan_and_inf():
    nan_f = _pack([1.0, float("nan"), 2.0], "f")
    inf_f = _pack([1.0, float("inf"), 2.0], "f")
    ref_f = _pack([1.0, 2.0, 2.0], "f")
    assert not planner.parity_ok(ref_f, nan_f, 3)
    assert not planner.parity_ok(ref_f, inf_f, 3)
    # identical NaN buffers must still fail the gate
    assert not planner.parity_ok(nan_f, nan_f, 3)
    nan_h = _pack([1.0, float("nan"), 2.0], "e")
    ref_h = _pack([1.0, 2.0, 2.0], "e")
    assert not planner.parity_ok(ref_h, nan_h, 1)
    assert not planner.parity_ok(nan_h, nan_h, 1)
    nan_bf = memoryview(
        b"".join(
            struct.pack("<H", struct.unpack("<I", struct.pack("<f", v))[0] >> 16)
            for v in [1.0, float("nan"), 2.0]
        )
    )
    ref_bf = memoryview(
        b"".join(
            struct.pack("<H", struct.unpack("<I", struct.pack("<f", v))[0] >> 16)
            for v in [1.0, 2.0, 2.0]
        )
    )
    assert not planner.parity_ok(ref_bf, nan_bf, 2)
    assert not planner.parity_ok(nan_bf, nan_bf, 2)


def test_emit_plan_stage0_names_host(tmp_path):
    stages = _stages(2)
    engines = ["a", "b"]
    lat, sw, par = _inputs(engines, stages, {("*", "b"): 1.0})
    r = planner.solve(stages, engines, lat, sw, par)
    doc = json.loads(planner.emit_plan(r, "sess2", tmp_path / "p.json").read_text())
    first = doc["stages"][0]
    assert "None" not in str(first["channel_in"])
    assert first["channel_in"].startswith("host-to-")


# -------------------------------------------------- looped co-location ----

def _expanded_loop_stages(n_expanded=12):
    """One moe stage per expanded layer; block [2,10) = phys 2..5 x2 passes."""
    return [Stage(ly, "moe") for ly in range(n_expanded)]


def test_loop_colocate_groups_maps_each_pass_to_its_physical_layer():
    stages = _expanded_loop_stages()
    groups = planner.loop_colocate_groups(stages, 2, 6, 2)
    assert groups == [(2, 6), (3, 7), (4, 8), (5, 9)]
    # count<2 or an empty block yields no constraints
    assert planner.loop_colocate_groups(stages, 2, 6, 1) == []
    assert planner.loop_colocate_groups(stages, 2, 2, 3) == []


def test_loop_colocate_groups_covers_every_component_of_a_pass():
    stages = [Stage(ly, c) for ly in range(12) for c in ("attn", "moe")]
    groups = planner.loop_colocate_groups(stages, 2, 6, 2)
    # phys 4 -> expanded layers 4 and 8, components attn+moe each
    assert groups[2] == (8, 9, 16, 17)


def _loop_inputs(engines, stages, lat_map, sw=5.0):
    return _inputs(engines, stages, lat_map, sw)


def test_dp_unmeasured_latency_is_infeasible_not_a_crash():
    # solve() indexed lat_us[(i,e)] directly: a parity-passing stage with no
    # measured latency crashed with KeyError, where the colocated path and
    # the single-engine totals already treat it as unpriced
    stages = _stages(2)
    engines = ["a", "b"]
    lat, switch, par = _inputs(engines, stages,
                               {("*", "a"): 5.0, ("*", "b"): 10.0}, sw=1.0)
    del lat[(3, "a")]  # stage 3 measured on b only
    r = planner.solve(stages, engines, lat, switch, par)
    assert r.assignment == ["a", "a", "a", "b"]
    assert r.total_us == 26.0
    assert r.best_single_engine == "b"  # a has no honest single-engine total


def test_dp_nan_latency_cannot_win_the_argmin():
    # a NaN latency reached the last stage's min(): nan loses every
    # comparison, so min() kept it when it was the first dict entry and the
    # planner emitted total_us=nan as a valid plan
    stages = _stages(2)
    engines = ["ghost", "real"]  # dict order puts the nan row first
    lat, switch, par = _inputs(engines, stages, {("*", "real"): 10.0})
    lat.update({(i, "ghost"): float("nan") for i in range(len(stages))})
    r = planner.solve(stages, engines, lat, switch, par)
    assert r.assignment == ["real"] * len(stages)
    assert math.isfinite(r.total_us)


def test_dp_negative_latency_is_infeasible_not_free():
    stages = _stages(2)
    engines = ["neg", "real"]
    lat, switch, par = _inputs(engines, stages,
                               {("*", "real"): 10.0, ("*", "neg"): -100.0})
    r = planner.solve(stages, engines, lat, switch, par)
    assert r.assignment == ["real"] * len(stages)
    assert r.total_us == 40.0 and r.best_single_engine == "real"


def test_dp_negative_switch_cost_cannot_be_taken():
    stages = _stages(2)
    engines = ["a", "b"]
    lat, switch, par = _inputs(engines, stages,
                               {("*", "a"): 60.0, ("*", "b"): 50.0})
    switch[("a", "b")] = -1000.0  # an impossible discount
    r = planner.solve(stages, engines, lat, switch, par)
    assert r.assignment == ["b"] * len(stages)


def test_colocated_negative_member_latency_prices_the_slot_infeasible():
    # a negative member latency used to drag a slot's folded latency below
    # zero - an impossible win the template DP took. An unpriced member
    # makes the whole slot infeasible, like a failed parity gate.
    stages = [Stage(ly, "moe") for ly in range(4)]
    engines = ["A", "B"]
    lat, sw, par = _loop_inputs(engines, stages,
                                {("*", "A"): 3.0, ("*", "B"): 5.0}, sw=1.0)
    lat[(2, "A")] = -100.0  # group {0,2} would fold to 3 + (-100) < 0
    groups = planner.loop_colocate_groups(stages, 0, 2, 2)
    r = planner.solve(stages, engines, lat, sw, par, colocate=groups)
    assert r.assignment == ["B", "A", "B", "A"]
    assert r.total_us == 19.0


def test_colocated_solve_forces_all_passes_onto_one_engine():
    # phys 4 (expanded 4 & 8) is faster split A/cpu,B/gpu; free DP splits the
    # group, the colocated DP must keep both passes on one engine.
    stages = _expanded_loop_stages()
    engines = ["gpu", "cpu"]
    lat_map = {("*", "gpu"): 5.0, ("*", "cpu"): 10.0,
               (4, "cpu"): 1.0, (8, "gpu"): 100.0}
    lat, sw, par = _loop_inputs(engines, stages, lat_map)
    free = planner.solve(stages, engines, lat, sw, par)
    # free DP keeps pass 0 on gpu (saving 4 < 10 switch) but moves pass 1 to
    # cpu (saving 90 > 10 switch) -> the physical layer's passes split
    assert free.assignment[4] == "gpu" and free.assignment[8] == "cpu"
    groups = planner.loop_colocate_groups(stages, 2, 6, 2)
    r = planner.solve(stages, engines, lat, sw, par, colocate=groups)
    for g in groups:
        assert len({r.assignment[i] for i in g}) == 1
    # both passes of phys 4 ride cpu together (1+1 beats gpu 5+100)
    assert r.assignment[4] == r.assignment[8] == "cpu"
    assert r.assignment[0] == "gpu"


def test_colocated_solve_wrap_transition_changes_the_template():
    # whole model is the loop block: T=2, P=2, groups {0,2} & {1,3}.
    stages = [Stage(ly, "moe") for ly in range(4)]
    engines = ["A", "B"]
    lat_map = {(i, e): (3.0 if (i % 2 == 0) == (e == "A") else 5.0)
               for i in range(4) for e in engines}
    # template (A,B) latencies 3+3 per pass; sw symmetric 2
    lat, sw, par = _loop_inputs(engines, stages, lat_map, sw=2.0)
    groups = planner.loop_colocate_groups(stages, 0, 2, 2)
    r = planner.solve(stages, engines, lat, sw, par, colocate=groups)
    # (A,B): lat 12 + intra 2*2 + wrap 1*2 = 18 > uniform 16 -> stays uniform
    assert len(set(r.assignment)) == 1 and r.total_us == 16.0
    lat, sw, par = _loop_inputs(engines, stages, lat_map, sw=1.0)
    r = planner.solve(stages, engines, lat, sw, par, colocate=groups)
    # (A,B): 12 + 2*1 + 1*1 = 15 < 16 -> the alternating template wins
    assert r.assignment == ["A", "B", "A", "B"] and r.total_us == 15.0


def test_colocated_solve_parity_must_hold_on_every_pass():
    # engine A fails parity on pass 1 of phys 0 (stage 2) -> the whole group
    # is B-only even though A is cheaper on pass 0.
    stages = [Stage(ly, "moe") for ly in range(4)]
    engines = ["A", "B"]
    lat, sw, par = _loop_inputs(engines, stages,
                                {("*", "A"): 1.0, ("*", "B"): 20.0})
    par[(2, "A")] = False
    groups = planner.loop_colocate_groups(stages, 0, 2, 2)
    r = planner.solve(stages, engines, lat, sw, par, colocate=groups)
    assert r.assignment[0] == r.assignment[2] == "B"
    # group {1,3} has no parity hole -> A
    assert r.assignment[1] == r.assignment[3] == "A"


def test_colocated_solve_rejects_bad_group_geometry():
    stages = _expanded_loop_stages()
    engines = ["gpu", "cpu"]
    lat, sw, par = _loop_inputs(engines, stages, {})
    with pytest.raises(ValueError, match="two colocate groups"):
        planner.solve(stages, engines, lat, sw, par, colocate=[(2, 6), (6, 8)])
    with pytest.raises(ValueError, match="out of range"):
        planner.solve(stages, engines, lat, sw, par, colocate=[(2, 99)])
    # aperiodic: groups don't tile the region at one stride
    with pytest.raises(ValueError, match="periodic"):
        planner.solve(stages, engines, lat, sw, par, colocate=[(2, 6), (3, 9)])
    # ungrouped stages inside the region break contiguity
    with pytest.raises(ValueError, match="periodic"):
        planner.solve(stages, engines, lat, sw, par, colocate=[(2, 6), (4, 8)])


def test_colocated_solve_multi_component_groups_stay_on_one_engine():
    # Review catch: attn+moe stages per layer put C=2 stages of each group
    # in every pass — P is the pass count, not the group size. The solver
    # must read the periodicity off the groups, not len(group).
    stages = [Stage(ly, c) for ly in range(12) for c in ("attn", "moe")]
    engines = ["A", "B"]
    groups = planner.loop_colocate_groups(stages, 2, 6, 2)
    assert groups == [(4, 5, 12, 13), (6, 7, 14, 15), (8, 9, 16, 17), (10, 11, 18, 19)]
    # phys 4's pass-1 components are awful on A: the slot must fold all four
    # members, so B (80) beats A (220) for the whole physical layer.
    lat_map = {("*", "A"): 10.0, ("*", "B"): 20.0,
               (16, "A"): 100.0, (17, "A"): 100.0}
    lat, sw, par = _loop_inputs(engines, stages, lat_map)
    r = planner.solve(stages, engines, lat, sw, par, colocate=groups)
    for g in groups:
        assert len({r.assignment[i] for i in g}) == 1
    assert r.assignment[8] == r.assignment[9] == "B"
    assert r.assignment[4] == "A"  # phys 2 has no parity hole -> stays on A
    assert len(r.assignment) == len(stages)
    # block lat 200 (g0+g1+g3 on A, g2 on B) + 2 passes x (A->B + B->A) x
    # sw=5 + wrap A->A + 40 prefix + 40 suffix = 300
    assert r.total_us == 300.0


def test_colocated_solve_free_prefix_and_suffix_still_choose():
    # block [2,10); prefix stages 0-1 faster on cpu, suffix 10-11 on gpu.
    stages = _expanded_loop_stages()
    engines = ["gpu", "cpu"]
    lat_map = {("*", "gpu"): 5.0, ("*", "cpu"): 10.0,
               (0, "cpu"): 1.0, (1, "cpu"): 1.0,
               (10, "gpu"): 1.0, (11, "gpu"): 1.0}
    lat, sw, par = _loop_inputs(engines, stages, lat_map, sw=5.0)
    groups = planner.loop_colocate_groups(stages, 2, 6, 2)
    r = planner.solve(stages, engines, lat, sw, par, colocate=groups)
    assert r.assignment[0] == r.assignment[1] == "cpu"
    assert r.assignment[10] == r.assignment[11] == "gpu"
    assert len(r.assignment) == len(stages)


def test_colocated_solve_accepts_min_unordered_group_input():
    # Review catch: group_of was built from caller order while the template
    # is indexed in slots (min) order - min-unordered input inverted the
    # assignment. Same groups, same answer regardless of input order.
    stages = _expanded_loop_stages()
    engines = ["gpu", "cpu"]
    lat_map = {("*", "gpu"): 5.0, ("*", "cpu"): 10.0,
               (4, "cpu"): 1.0, (8, "gpu"): 100.0}
    lat, sw, par = _loop_inputs(engines, stages, lat_map)
    groups = planner.loop_colocate_groups(stages, 2, 6, 2)
    shuffled = [groups[1], groups[0]] + groups[2:]
    assert [min(g) for g in shuffled] != sorted(min(g) for g in shuffled)
    r_sorted = planner.solve(stages, engines, lat, sw, par, colocate=groups)
    r_shuffled = planner.solve(stages, engines, lat, sw, par, colocate=shuffled)
    assert r_shuffled.assignment == r_sorted.assignment
    assert r_shuffled.total_us == r_sorted.total_us
    for g in shuffled:
        assert len({r_shuffled.assignment[i] for i in g}) == 1


def test_plan_split_single_layer_has_no_cut():
    assert planner.plan_split([1.0], [0.5], 4) == {"error": "no plan"}
    assert planner.plan_split([], [], 4) == {"error": "no plan"}


def test_plan_split_refuses_nonpositive_chunks():
    for bad in (0, -3):
        assert planner.plan_split([1.0, 2.0], [2.0, 1.0], bad) == {"error": "no plan"}


def test_plan_split_finds_the_complementary_cut():
    out = planner.plan_split([0.1, 9.9], [9.9, 0.1], 2)
    assert out["cut"] == 1 and out["split_wins"]
    # one engine strictly slower everywhere: the fill pays both engines, so the
    # split cannot beat running every chunk on the fast one alone
    out = planner.plan_split([1.0, 1.0, 1.0], [9.0, 9.0, 9.0], 3)
    assert out["cut"] in (1, 2) and not out["split_wins"]
