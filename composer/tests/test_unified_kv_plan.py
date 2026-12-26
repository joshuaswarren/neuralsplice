import json

import pytest

from hccomposer.planfile import load_plan
from hccomposer.planner import EngineCost, Request, Single, UnifiedMemoryKV, choose, estimate
from hccomposer.router import needs


def _costs():
    producer = EngineCost("prefill", (0.05, 0.001, 0.0), (0.3, 0.001), "given", kv_export_Bps=1)
    consumer = EngineCost("decode", (0.5, 0.002, 0.0), (0.003, 0.0001), "given", kv_import_Bps=1)
    return producer, consumer


def test_planner_prices_view_attach_once_only_if_decode_continues():
    producer, consumer = _costs()
    mode = UnifiedMemoryKV(producer, consumer, attach_s=0.007)
    first = estimate(mode, Request(64, 1))
    more = estimate(mode, Request(64, 9))
    assert first.total_s == first.ttft_s == more.ttft_s == pytest.approx(0.114)
    # No RTT, payload geometry, or the deliberately tiny export/import rates.
    assert more.total_s == pytest.approx(first.ttft_s + 0.007 + consumer.decode_run(65, 8))
    assert needs(mode) == (("prefill", "prefill"), ("decode", "decode"))


def test_better_estimate_still_needs_parity_admission():
    producer, consumer = _costs()
    single, split = Single(consumer), UnifiedMemoryKV(producer, consumer, 0.007)
    request = Request(64, 9)
    blocked = choose([single, split], request, active=lambda _: False)
    assert blocked.chosen.label == single.label
    assert blocked.gated == (split.label,)
    allowed = choose([single, split], request, active=lambda m: m is split)
    assert allowed.chosen.label == split.label


def test_offline_plan_accepts_no_link_but_loopback_router_does_not_admit(tmp_path):
    producer, consumer = _costs()
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({
        "engines": {m.name: {"prefill_s": m.prefill_s, "decode_s": m.decode_s} for m in (producer, consumer)},
        "modes": [{"type": "single", "engine": "decode"},
                  {"type": "unified-kv", "prefill": "prefill", "decode": "decode", "attach_s": 0.007}],
    }))
    offline = load_plan(path)
    assert isinstance(offline.modes[1][0], UnifiedMemoryKV)
    assert offline.modes[1][1] is None
    loopback = load_plan(path, local_engines={"prefill", "decode"})
    assert [type(mode) for mode, _ in loopback.modes] == [Single]
    assert "in-process" in loopback.blocked_modes[offline.modes[1][0].label]
