"""KVQSA routing summaries parked with conversation roots (#15780):
a resuming session re-admits only the selected top-K global pages."""

from hccomposer.convcache import BYTES_PER_TOKEN, ENTRY_OVERHEAD_BYTES, ConversationCache


def test_park_carries_the_kvqsa_summary():
    cache = ConversationCache(ENTRY_OVERHEAD_BYTES * 64)
    cache.park("sA", "d1", "apple", list(range(512)),
               kvqsa_pages=[2, 9, 40, 100], kvqsa_page_tokens=16)
    entry = cache.lookup("sA", "d1")
    assert entry is not None
    assert entry.kvqsa_pages == (2, 9, 40, 100)
    assert entry.kvqsa_page_tokens == 16
    # resume imports 4 pages * 16 tokens instead of the 512-token boundary
    assert entry.resumable_tokens == 64


def test_resumable_tokens_defaults_to_the_full_boundary():
    cache = ConversationCache(1024)
    cache.park("sA", "d1", "apple", [1, 2, 3])
    assert cache.lookup("sA", "d1").resumable_tokens == 3


def test_kvqsa_pages_count_against_the_byte_cap():
    # 3 root ids + 4 page ids = 7 uint32s over the fixed overhead
    cap = ENTRY_OVERHEAD_BYTES + BYTES_PER_TOKEN * 7
    cache = ConversationCache(cap)
    cache.park("sA", "d1", "apple", [1, 2, 3],
               kvqsa_pages=[0, 1, 2, 3], kvqsa_page_tokens=16)
    assert len(cache) == 1
    cache.park("sB", "d2", "apple", [1, 2, 3],
               kvqsa_pages=[0, 1, 2, 3, 4], kvqsa_page_tokens=16)
    # an over-cap entry is refused, not placed: the first survives
    assert len(cache) == 1
    assert cache.lookup("sB", "d2") is None
    assert cache.lookup("sA", "d1").kvqsa_pages == (0, 1, 2, 3)
    assert cache.stats()["evictions"] == 1


def test_reparks_refresh_the_summary():
    cache = ConversationCache(4096)
    cache.park("sA", "d1", "apple", [1, 2], kvqsa_pages=[0],
               kvqsa_page_tokens=16)
    cache.park("sA", "d1", "apple", [1, 2, 3],
               kvqsa_pages=[0, 5], kvqsa_page_tokens=32)
    entry = cache.lookup("sA", "d1")
    assert entry.root_ids == (1, 2, 3)
    assert entry.kvqsa_pages == (0, 5)
    assert entry.kvqsa_page_tokens == 32
    assert entry.resumable_tokens == 3  # 2 pages * 32 > boundary of 3
