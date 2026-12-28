"""Host-RAM conversation parking for the root-lease table (Workbook #217/#219).

The router's `_roots` table is a bounded lease registry: under budget
pressure, a TTL expiry, a `drop_root` or an engine migration, the
composer-side evidence of a session's retained prefix evaporates even when
the engine may still hold the KV. `ConversationCache` parks that evidence
in plain host RAM — `(session, digest) -> parked root ids + owning engine`
— so a returning session recovers its routing context instead of starting
cold. For ArtRL-style hot adapter/LoRA reloads this is the difference
between a group-scoped cache that stays near its steady hit rate and a
full cold cliff on every reload: rotating a `group_id` salt invalidates
only that group's leases; the parked evidence of every other group
survives.

Contract:

* Entries are accounting only — the token-id root boundary and the engine
  that last held it. No KV bytes live here; a park-hit is evidence the
  composer uses to re-admit a lease, never a correctness claim.
* Capacity is a byte cap (`--conversation-cache-mib`): each entry costs a
  fixed overhead plus 4 bytes per parked token id. Over the cap, the
  least-recently-parked entry is evicted atomically — *clean eviction*:
  entries are never partially dropped and in-flight state is never held,
  since only dead/dropped/expired/idle context is ever parked.
* Metrics are honest counters: `hits` count lease-admissions recovered
  from a parked entry, `misses` count lookups that found nothing,
  `parks`/`evictions` count writes. `hit_rate` is hits/(hits+misses) or
  None until the first lookup — never a fabricated number.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

SCHEMA = "conversation-cache/1"
ENTRY_OVERHEAD_BYTES = 96  # key strings + engine + counters, approximate
BYTES_PER_TOKEN = 4        # each root id is one uint32


@dataclass
class ParkedRoot:
    """One parked conversation root: composer-side evidence of a lease.

    ``kvqsa_pages``/``kvqsa_page_tokens`` carry the optional KVQSA routing
    summary (KVQSA): the selected top-K global page indices a resuming
    session needs instead of the full dense root. Still accounting only —
    the composer never holds KV bytes, it just records which pages a
    cross-box or host-RAM resume would import."""

    engine: str
    root_ids: tuple[int, ...]
    parked_at: int     # parking counter, not wall time — order is stable
    visits: int = 0
    bytes_: int = 0
    kvqsa_pages: tuple[int, ...] = ()
    kvqsa_page_tokens: int = 0

    @property
    def size(self) -> int:
        n = len(self.root_ids) + len(self.kvqsa_pages)
        return self.bytes_ or ENTRY_OVERHEAD_BYTES + BYTES_PER_TOKEN * n

    @property
    def resumable_tokens(self) -> int:
        """Tokens a top-K resume must import; the full boundary when no
        QSA summary was parked."""
        if not self.kvqsa_pages or self.kvqsa_page_tokens <= 0:
            return len(self.root_ids)
        return min(len(self.root_ids),
                   len(self.kvqsa_pages) * self.kvqsa_page_tokens)


class ConversationCache:
    """A byte-capped, insertion-ordered parking lot for evicted root context.

    `cap_bytes` comes from --conversation-cache-mib. The cache is
    deterministic given the same call sequence: eviction order is the
    parking counter, never wall time.
    """

    def __init__(self, cap_bytes: int) -> None:
        if cap_bytes <= 0:
            raise ValueError("cap_bytes must be positive (0 disables the cache instead)")
        self._cap = cap_bytes
        self._entries: dict[tuple[str, str], ParkedRoot] = {}
        # Boundary fallback keeps first-insertion order even after a re-park.
        self._park_order: OrderedDict[tuple[str, str], None] = OrderedDict()
        self._counter = 0
        self._bytes = 0
        self.parks = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def bytes(self) -> int:
        return self._bytes

    def park(self, session: str, digest: str, engine: str,
             root_ids: Sequence[int],
             kvqsa_pages: Sequence[int] = (),
             kvqsa_page_tokens: int = 0) -> None:
        """Park a root's context; over-cap entries evict oldest-parked first.

        Re-parking an existing key refreshes it in place (newest boundary
        wins — the parked copy is advisory, never a resurrection).
        ``kvqsa_pages`` is the optional top-K page set a resuming session
        would import; it costs the same 4 bytes per id
        as a root token."""
        ids = tuple(int(i) for i in root_ids)
        pages = tuple(int(p) for p in kvqsa_pages)
        self._counter += 1
        entry = ParkedRoot(engine, ids, self._counter,
                           kvqsa_pages=pages,
                           kvqsa_page_tokens=int(kvqsa_page_tokens))
        self.parks += 1
        if entry.size > self._cap:
            # Count the rejection without displacing even a same-key root.
            self.evictions += 1
            return
        key = (session, digest)
        old = self._entries.get(key)
        if old is not None:
            self._bytes -= old.size
        self._entries[key] = entry
        self._park_order[key] = None
        self._park_order.move_to_end(key)
        self._bytes += entry.size
        while self._bytes > self._cap:
            self._remove(next(iter(self._park_order)))
            self.evictions += 1

    def lookup(self, session: str, digest: str,
               root_ids: Sequence[int] = ()) -> ParkedRoot | None:
        """Recover a parked root for a lease admission. A hit refreshes the
        entry's visit counter but not its park order — a cold-resume of a
        stale root should not immortalize it.

        The exact (session, digest) key is tried first; on a miss, a parked
        entry of the same session with an identical token boundary still
        counts — that is the ArtRL rotation case, where the group salt moved
        the key but the conversation's root did not."""
        entry = self._entries.get((session, digest))
        if entry is None and root_ids:
            ids = tuple(int(i) for i in root_ids)
            entry = next((e for (s, _), e in self._entries.items()
                          if s == session and e.root_ids == ids), None)
        if entry is None:
            self.misses += 1
            return None
        entry.visits += 1
        self.hits += 1
        return entry

    def peek(self, session: str, digest: str) -> ParkedRoot | None:
        """Advisory read with no metric side effects - routing bias asks
        'did this context park?' without recording a recovery; the real
        admission lookup counts the hit exactly once."""
        return self._entries.get((session, digest))

    def drop_session(self, session: str) -> int:
        """Forget every parked root of a session (an explicit drop parks the
        context; an explicit *forget* is the opposite and must erase it)."""
        keys = [k for k in self._entries if k[0] == session]
        for k in keys:
            self._remove(k)
        return len(keys)

    def _remove(self, key: tuple[str, str]) -> None:
        del self._park_order[key]
        self._bytes -= self._entries.pop(key).size

    def stats(self) -> dict[str, Any]:
        lookups = self.hits + self.misses
        return {
            "schema": SCHEMA,
            "entries": len(self._entries),
            "bytes": self._bytes,
            "cap_bytes": self._cap,
            "mib_cap": round(self._cap / 2 ** 20, 3),
            "parks": self.parks,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "hit_rate": round(self.hits / lookups, 4) if lookups else None,
        }
