"""Root-cache admission under simultaneous count and token pressure; no engines."""

from unittest.mock import Mock

import pytest

from hccomposer.parity import ParityLedger
from hccomposer.planner import EngineCost, Single
from hccomposer.router import Endpoint, Router, _RootPrefix


def _router(tmp_path, token_quota, max_roots=None):
    name = "engine"
    cost = EngineCost(name, (0.0, 0.001, 0.0), (0.001, 0.0), "given")
    router = Router([(Single(cost), None)], {name: Endpoint("http://127.0.0.1:1", "m")},
                    ParityLedger(tmp_path / "parity"), kv_quota_tokens=token_quota,
                    conversation_cache_mib=1)
    if max_roots is not None:
        router._max_roots = max_roots
    return router


def _hold(router, session, ids):
    lease, new, parked = router._root_lease(_RootPrefix(session, ids), "engine")
    assert lease is not None and new == 1 and not parked
    return lease


def _idle(router, session, ids):
    lease = _hold(router, session, ids)
    router._release_root(lease)
    return lease


def _snapshot(router):
    return {lease.session: (lease.generation, lease.refcount) for lease in router._roots.values()}


@pytest.mark.parametrize("max_roots", [1, 64])
def test_oversized_root_never_parks_a_warm_root_even_at_the_count_cap(tmp_path, max_roots):
    router = _router(tmp_path, max_roots, max_roots=None if max_roots == 64 else max_roots)
    assert router._max_roots == max_roots
    ready = [_idle(router, f"warm-{i}", [i + 1]) for i in range(max_roots)]
    before = _snapshot(router)

    assert router._root_lease(_RootPrefix("oversized", [100] * (max_roots + 1)), "engine") == (None, 1, False)
    assert _snapshot(router) == before
    assert router.metrics()["kv_prefix_cache"]["refusals"] == 1
    assert router.metrics()["conversation_parking"]["parks"] == 0

    reused, new, parked = router._root_lease(_RootPrefix("warm-0", [1]), "engine")
    assert reused is ready[0] and new == 0 and not parked
    router._release_root(reused)


def test_request_blocked_by_inflight_tokens_runs_leaseless_without_eviction(tmp_path, monkeypatch):
    router = _router(tmp_path, 6, max_roots=2)
    held = _hold(router, "held", [1, 2, 3, 4])
    warm = _idle(router, "warm", [7, 8])
    before = _snapshot(router)
    monkeypatch.setattr(router, "_healthy_engines", lambda: {"engine"})
    run = Mock(side_effect=lambda *_, **__: {"content": "ok", "tokens": [99]})
    monkeypatch.setattr(router, "_run", run)

    refused = router.complete({"prompt": [10, 11, 12, 13], "session": "new", "root_prefix": 3})
    assert refused["token_ids"] == [99]
    assert "root_epoch" not in refused["timings"] and not run.call_args.kwargs
    assert _snapshot(router) == before
    assert router.metrics()["kv_prefix_cache"]["refusals"] == 1

    after = router.complete({"prompt": [7, 8, 9], "session": "warm", "root_prefix": 2})
    assert after["timings"]["root_epoch"] == warm.generation
    assert after["timings"]["lease_new"] == 0
    assert run.call_args.kwargs == {"cache_prompt": True, "root_epoch": warm.generation}
    assert _snapshot(router) == before
    router._release_root(held)


@pytest.mark.parametrize("token_quota", [6, 0], ids=["exact-fit", "count-only"])
def test_feasible_admission_still_evicts_idle_root_at_count_cap(tmp_path, token_quota):
    router = _router(tmp_path, token_quota, max_roots=2)
    held = _hold(router, "held", [1, 2, 3, 4])
    _idle(router, "warm", [7, 8])

    incoming = _hold(router, "incoming", [10, 11])
    assert _snapshot(router) == {"held": (held.generation, 1), "incoming": (incoming.generation, 1)}
    assert router.metrics()["conversation_parking"]["parks"] == 1
    assert router.metrics()["kv_prefix_cache"]["refusals"] == 0
    assert router._kv_tokens_used() == 6
    router._release_root(incoming)
    router._release_root(held)


def test_feasible_admission_enforces_token_quota_after_freeing_a_slot(tmp_path):
    router = _router(tmp_path, 8, max_roots=3)
    held = _hold(router, "held", [1, 2])
    _idle(router, "warm-a", [7, 8, 9])
    _idle(router, "warm-b", [14, 15, 16])

    incoming = _hold(router, "incoming", [20, 21, 22, 23])
    assert _snapshot(router) == {"held": (held.generation, 1), "incoming": (incoming.generation, 1)}
    assert router._kv_tokens_used() == 6
    assert router.metrics()["conversation_parking"]["parks"] == 2
    router._release_root(incoming)
    router._release_root(held)


def test_feasible_count_cannot_evict_a_held_root_even_with_token_headroom(tmp_path):
    router = _router(tmp_path, 16, max_roots=1)
    held = _hold(router, "held", [1])
    assert router._root_lease(_RootPrefix("incoming", [2]), "engine") == (None, 1, False)
    assert _snapshot(router) == {"held": (held.generation, 1)}
    assert router.metrics()["conversation_parking"]["parks"] == 0
    router._release_root(held)


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), -1.0, "abc", 10 ** 400])
def test_a_conversation_cache_budget_outside_the_representable_range_is_refused(tmp_path, bad):
    with pytest.raises(ValueError, match="conversation_cache_mib must be a finite non-negative"):
        Router([(Single(EngineCost("engine", (0.0, 0.001, 0.0), (0.001, 0.0), "given")), None)],
               {"engine": Endpoint("http://127.0.0.1:1", "m")},
               ParityLedger(tmp_path / "parity"), conversation_cache_mib=bad)


def test_a_budget_past_what_a_byte_cap_holds_is_refused(tmp_path):
    with pytest.raises(ValueError, match="past what a byte cap can hold"):
        Router([(Single(EngineCost("engine", (0.0, 0.001, 0.0), (0.001, 0.0), "given")), None)],
               {"engine": Endpoint("http://127.0.0.1:1", "m")},
               ParityLedger(tmp_path / "parity"), conversation_cache_mib=1e305)


def test_the_budget_becomes_the_cache_byte_cap_exactly(tmp_path):
    router = Router([(Single(EngineCost("engine", (0.0, 0.001, 0.0), (0.001, 0.0), "given")), None)],
                    {"engine": Endpoint("http://127.0.0.1:1", "m")},
                    ParityLedger(tmp_path / "parity"), conversation_cache_mib=0.5)
    assert router._convcache is not None
    assert router._convcache._cap == int(0.5 * 2 ** 20)
