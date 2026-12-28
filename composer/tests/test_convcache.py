"""Host-RAM conversation parking (conversation-cache/1): byte-capped, ordered, honest metrics."""

import pytest

from hccomposer.convcache import BYTES_PER_TOKEN, ENTRY_OVERHEAD_BYTES, ConversationCache


def test_park_and_lookup_counts_a_hit():
    cache = ConversationCache(ENTRY_OVERHEAD_BYTES * 64)
    cache.park("sA", "d1", "apple", [1, 2, 3])
    entry = cache.lookup("sA", "d1", [1, 2, 3])
    assert entry is not None and entry.engine == "apple" and entry.root_ids == (1, 2, 3)
    stats = cache.stats()
    assert (stats["parks"], stats["hits"], stats["misses"]) == (1, 1, 0)
    assert stats["hit_rate"] == 1.0


def test_unknown_lookup_counts_a_miss():
    cache = ConversationCache(1024)
    assert cache.lookup("sA", "d1", [1, 2, 3]) is None
    assert cache.stats()["misses"] == 1 and cache.stats()["hit_rate"] == 0.0
    # No lookups yet -> hit_rate is absent, never a fabricated 0/1.
    assert ConversationCache(1024).stats()["hit_rate"] is None


def test_oldest_parked_evicts_first_under_the_cap():
    cap = 2 * (ENTRY_OVERHEAD_BYTES + BYTES_PER_TOKEN * 3)
    cache = ConversationCache(cap)
    cache.park("sA", "d1", "apple", [1, 2, 3])
    cache.park("sB", "d2", "apple", [4, 5, 6])
    cache.park("sC", "d3", "apple", [7, 8, 9])  # over cap -> oldest (sA) evicts
    assert cache.lookup("sA", "d1") is None
    assert cache.peek("sB", "d2") is not None and cache.peek("sC", "d3") is not None
    assert cache.stats()["evictions"] == 1
    # A miss was counted for the evicted lookup, but peek counted nothing.
    assert (cache.hits, cache.misses) == (0, 1)


def test_an_oversized_entry_does_not_park():
    cache = ConversationCache(ENTRY_OVERHEAD_BYTES + BYTES_PER_TOKEN * 2)
    cache.park("sA", "d1", "apple", list(range(10)))  # bigger than the whole cap
    assert len(cache) == 0 and cache.bytes == 0
    assert cache.stats()["evictions"] == 1


def test_reparking_refreshes_the_boundary():
    cache = ConversationCache(1024)
    cache.park("sA", "d1", "apple", [1, 2])
    cache.park("sA", "d1", "b60", [1, 2, 3, 4])  # newest boundary wins
    entry = cache.lookup("sA", "d1")
    assert entry.engine == "b60" and entry.root_ids == (1, 2, 3, 4)
    assert len(cache) == 1 and cache.parks == 2


def test_repark_refreshes_eviction_order_but_not_boundary_fallback_order():
    cap = 3 * (ENTRY_OVERHEAD_BYTES + BYTES_PER_TOKEN)
    cache = ConversationCache(cap)
    cache.park("chat", "first", "apple", [1])
    cache.park("chat", "second", "b60", [1])
    cache.park("other", "third", "apple", [2])
    cache.park("chat", "first", "new-engine", [1])

    fallback = cache.lookup("chat", "rotated", [1])
    assert fallback is not None and fallback.engine == "new-engine"
    exact = cache.lookup("chat", "second")
    assert exact is not None and exact.engine == "b60"
    cache.park("long", "fourth", "apple", [3] * (ENTRY_OVERHEAD_BYTES // BYTES_PER_TOKEN + 2))

    assert cache.peek("chat", "second") is None
    assert cache.peek("other", "third") is None
    assert cache.peek("chat", "first") is not None
    assert (len(cache), cache.bytes, cache.evictions) == (2, cap, 2)


def test_the_boundary_fallback_covers_a_group_rotation():
    """A rotated group_id changes the digest but not the conversation's root:
    the same-session same-boundary parked entry still recovers."""
    cache = ConversationCache(4096)
    cache.park("sA", "g1-salted-digest", "apple", [11, 22, 33])
    entry = cache.lookup("sA", "g2-salted-digest", [11, 22, 33])
    assert entry is not None and entry.engine == "apple"
    # A different session on the same boundary must not recover it.
    assert cache.peek("sB", "g2-salted-digest") is None
    # ...and a different boundary for the same session misses too.
    assert cache.lookup("sA", "g2-salted-digest", [11, 22, 44]) is None


def test_peek_is_advisory_and_counts_nothing():
    cache = ConversationCache(1024)
    cache.park("sA", "d1", "apple", [1])
    assert cache.peek("sA", "d1") is not None and cache.peek("sB", "d1") is None
    assert (cache.hits, cache.misses) == (0, 0)


def test_drop_session_forgets_only_that_session():
    cap = 3 * (ENTRY_OVERHEAD_BYTES + BYTES_PER_TOKEN)
    cache = ConversationCache(cap)
    cache.park("sA", "d1", "apple", [1])
    cache.park("sA", "d2", "apple", [2])
    cache.park("sB", "d3", "apple", [3])
    assert cache.drop_session("sA") == 2
    assert len(cache) == 1 and cache.peek("sB", "d3") is not None

    for i in range(3):
        cache.park("sC", str(i), "apple", [4])
    assert cache.peek("sB", "d3") is None
    assert (len(cache), cache.bytes, cache.evictions) == (3, cap, 1)


def test_byte_accounting_is_honest():
    cache = ConversationCache(4096)
    cache.park("sA", "d1", "apple", [1, 2, 3, 4])
    stats = cache.stats()
    assert stats["bytes"] == ENTRY_OVERHEAD_BYTES + BYTES_PER_TOKEN * 4
    assert stats["entries"] == 1


def test_a_nonpositive_cap_is_refused():
    with pytest.raises(ValueError):
        ConversationCache(0)


def test_oversized_admission_preserves_parked_roots_even_on_replacement():
    cap = 2 * (ENTRY_OVERHEAD_BYTES + BYTES_PER_TOKEN)
    cache = ConversationCache(cap)
    cache.park("a", "d1", "apple", [1])
    cache.park("b", "d2", "b60", [2])
    oversized = range(cap // BYTES_PER_TOKEN + 1)
    cache.park("c", "d3", "apple", oversized)
    cache.park("a", "d1", "b60", oversized)
    assert cache.peek("c", "d3") is None
    assert len(cache) == 2 and cache.bytes == cap
    assert cache.peek("a", "d1").root_ids == (1,)
    assert cache.peek("b", "d2").root_ids == (2,)
    assert cache.evictions == 2  # Only the rejected entries count.
