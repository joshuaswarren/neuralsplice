from itertools import pairwise, product
from math import inf

import pytest

from layersplice.planner import plan_stages


def _plan(timings, cap, handoff):
    n_layers = len(next(iter(timings.values()))) // 2
    cost = {
        engine: {"attn": per_part[::2], "mlp": per_part[1::2]}
        for engine, per_part in timings.items()
    }
    return plan_stages(cost, n_layers, handoff_ms=handoff, max_stages=cap)


def test_capped_plan_keeps_slower_prefix_with_a_stage_left():
    timings = {"gpu": (4, 7, 1, 8), "ane": (2, 6, 7, 1)}
    # The cheapest prefix through position 3 uses ANE then GPU (10 ms),
    # exhausting the cap. Keeping the 12 ms GPU-only prefix leaves room to
    # switch to ANE for the last MLP and beats the 16 ms ANE-only plan.
    assert _plan(timings, cap=2, handoff=1) == {
        "pred_ms": 14,
        "single": {"engine": "ane", "ms": 16},
        "split_wins": True,
        "stages": [
            {"engine": "gpu", "start": 0, "end": 3, "ms": 12,
             "parts": ["attn", "mlp"], "layers": "0:2"},
            {"engine": "ane", "start": 3, "end": 4, "ms": 1,
             "parts": ["mlp"], "layers": "1:2"},
        ],
    }


@pytest.mark.parametrize("cap", [None, 0, 1, 2, 3, 6])
@pytest.mark.parametrize("handoff", [0, 1.5, 9])
@pytest.mark.parametrize("timings", [
    {"gpu": (4, 7, 1, 8), "ane": (2, 6, 7, 1)},
    {"gpu": (1, 9, 2, 8, 1, 9), "ane": (8, 2, 9, 1, 8, 1),
     "cpu": (3, 3, 3, 3, 3, 3)},
    {"gpu": (1, 4, 1, 2), "ane": (1, 4, 1, 2)},
])
def test_plan_matches_exhaustive_assignment_oracle(timings, handoff, cap):
    n_positions = len(next(iter(timings.values())))
    expected = (inf, inf)
    for path in product(timings, repeat=n_positions):
        switches = sum(a != b for a, b in pairwise(path))
        if not cap or switches < cap:
            work = sum(timings[engine][i] for i, engine in enumerate(path))
            expected = min(expected, (work + switches * handoff, switches + 1))

    result = _plan(timings, cap, handoff)
    stages = result["stages"]
    assert (result["pred_ms"], len(stages)) == expected
    assert result["split_wins"] == (expected[0] < min(map(sum, timings.values())))
    end = 0
    for stage in stages:
        start, stop = stage["start"], stage["end"]
        assert start == end and start < stop <= n_positions
        assert stage["ms"] == sum(timings[stage["engine"]][start:stop])
        end = stop
    assert end == n_positions
    assert all(a["engine"] != b["engine"] for a, b in pairwise(stages))
    assert sum(s["ms"] for s in stages) + (len(stages) - 1) * handoff == expected[0]


def test_capped_plan_reports_when_no_engine_can_cover_the_required_span():
    timings = {"gpu": (1, 1, inf, inf), "ane": (inf, inf, 1, 1)}
    assert _plan(timings, cap=1, handoff=0.5) == {"error": "no plan"}
    result = _plan(timings, cap=2, handoff=0.5)
    assert result["pred_ms"] == 4.5
    assert result["split_wins"]
