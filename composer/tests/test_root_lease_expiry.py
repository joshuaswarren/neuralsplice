"""Root lease admission with a fake clock and no engines or background threads."""
from types import SimpleNamespace

import pytest

from hccomposer import router as router_module
from hccomposer.parity import ParityLedger
from hccomposer.router import Router, _RootPrefix


@pytest.fixture
def router_and_clock(tmp_path, monkeypatch):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(router_module, "time", SimpleNamespace(monotonic=lambda: clock.now))
    router = Router((), {}, ParityLedger(tmp_path / "parity"),
                    kv_quota_tokens=3, conversation_cache_mib=1)
    router._root_ttl_s = 10.0
    return router, clock


@pytest.mark.parametrize("seconds_past_deadline", [0, 5])
def test_expired_held_lease_cannot_be_reused(router_and_clock, seconds_past_deadline):
    router, clock = router_and_clock
    root = (_RootPrefix("session-a", (1, 2, 3)), "apple")
    old, new, parked = router._root_lease(*root)
    assert old is not None and new == 1 and not parked
    deadline = old.expires_at
    clock.now = deadline + seconds_past_deadline

    # A concurrent arrival at or beyond the deadline must not renew the held
    # generation, count a hit, or pretend to have already parked that root.
    assert router._root_lease(*root) == (None, 1, False)
    assert old.refcount == 1
    assert old.expires_at == deadline
    assert router.metrics()["kv_prefix_cache"]["hits"] == 0
    assert router.metrics()["kv_prefix_cache"]["refusals"] == 1
    assert router.metrics()["conversation_parking"]["parks"] == 0
    # The expired hold still consumes its token quota until its owner releases it.
    assert router._root_lease(_RootPrefix("session-b", (4,)), "apple") == (None, 1, False)

    router._release_root(old)
    fresh, new, parked = router._root_lease(*root)
    assert fresh is not None and new == 1 and parked
    assert fresh.generation > old.generation
    assert router.metrics()["conversation_parking"]["parks"] == 1
    router._release_root(fresh)


def test_unexpired_held_lease_can_still_be_reused(router_and_clock):
    router, clock = router_and_clock
    root = (_RootPrefix("session-a", (1, 2, 3)), "apple")
    first, new, parked = router._root_lease(*root)
    assert first is not None and new == 1 and not parked
    deadline = first.expires_at
    clock.now = deadline - 1

    again, new, parked = router._root_lease(*root)
    assert again is first and new == 0 and not parked
    assert first.refcount == 2
    assert first.expires_at == clock.now + router._root_ttl_s
    assert router.metrics()["kv_prefix_cache"]["hits"] == 1
    router._release_root(first)
    router._release_root(again)
