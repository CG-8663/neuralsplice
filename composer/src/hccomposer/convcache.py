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

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

SCHEMA = "conversation-cache/1"
ENTRY_OVERHEAD_BYTES = 96  # key strings + engine + counters, approximate
BYTES_PER_TOKEN = 4        # each root id is one uint32


@dataclass
class ParkedRoot:
    """One parked conversation root: composer-side evidence of a lease."""

    engine: str
    root_ids: tuple[int, ...]
    parked_at: int     # parking counter, not wall time — order is stable
    visits: int = 0
    bytes_: int = 0

    @property
    def size(self) -> int:
        return self.bytes_ or ENTRY_OVERHEAD_BYTES + BYTES_PER_TOKEN * len(self.root_ids)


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
             root_ids: Sequence[int]) -> None:
        """Park a root's context; over-cap entries evict oldest-parked first.

        Re-parking an existing key refreshes it in place (newest boundary
        wins — the parked copy is advisory, never a resurrection)."""
        ids = tuple(int(i) for i in root_ids)
        key = (session, digest)
        old = self._entries.get(key)
        if old is not None:
            self._bytes -= old.size
        self._counter += 1
        entry = ParkedRoot(engine, ids, self._counter)
        self._entries[key] = entry
        self._bytes += entry.size
        self.parks += 1
        while self._bytes > self._cap and len(self._entries) > 1:
            self._evict_oldest()
        if self._bytes > self._cap:
            # A single entry bigger than the whole cap does not park at all —
            # clean eviction means absent, not a partial or oversized slot.
            self._entries.pop(key, None)
            self._bytes -= entry.size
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
            self._bytes -= self._entries.pop(k).size
        return len(keys)

    def _evict_oldest(self) -> bool:
        if not self._entries:
            return False
        key = min(self._entries, key=lambda k: self._entries[k].parked_at)
        self._bytes -= self._entries.pop(key).size
        self.evictions += 1
        return True

    def stats(self) -> dict[str, Any]:
        lookups = self.hits + self.misses
        return {
            "schema": SCHEMA,
            "entries": len(self._entries),
            "bytes": self._bytes,
            "mib_cap": round(self._cap / 2 ** 20, 3),
            "parks": self.parks,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "hit_rate": round(self.hits / lookups, 4) if lookups else None,
        }
