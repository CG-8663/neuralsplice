"""Delta-only handoffs: a repeated compulsory handoff with the same prompt IDs transfers only the tail."""

import numpy as np
import pytest
from conftest import S

from xkv import node


def test_repeated_handoff_with_the_same_ids_transfers_only_the_tail(prefill_node):
    engine, addr = prefill_node
    cache: dict = {}
    s1: dict = {}
    first, _ = node.fetch(addr, [11, 12, 13, 14, 15], prefix_tokens=3, prefix_cache=cache, stats=s1)
    assert first.desc.extra["prefix_hit"] is False and first.desc.wire_start == 0
    assert first.desc.tail_offset_tokens == 3
    s2: dict = {}
    second, _ = node.fetch(addr, [11, 12, 13, 14, 15], prefix_tokens=3, prefix_cache=cache, stats=s2)
    assert second.desc.extra["prefix_hit"] is True and second.desc.wire_start == 3
    assert s2["rx_bytes"] < s1["rx_bytes"]
    assert engine.requests == [[11, 12, 13, 14, 15], [11, 12, 13, 14, 15]]


def test_changed_prompt_ids_is_a_miss_and_full_transfer(prefill_node):
    engine, addr = prefill_node
    cache: dict = {}
    node.fetch(addr, [11, 12, 13, 14, 15], prefix_tokens=3, prefix_cache=cache)
    changed, _ = node.fetch(addr, [11, 12, 99, 14, 15], prefix_tokens=3, prefix_cache=cache)
    assert changed.desc.extra["prefix_hit"] is False and changed.desc.wire_start == 0
    assert changed.desc.tail_offset_tokens == 3  # a changed prefix is a miss: the full stream crosses


def test_bad_digest_falls_back_to_full_transfer_and_reseeds_the_cache(prefill_node):
    engine, addr = prefill_node
    cache: dict = {addr: {("fake", "ab" * 32): None}}  # a stale/wrong held digest
    seq, _ = node.fetch(addr, [11, 12, 13, 14, 15], prefix_tokens=3, prefix_cache=cache)
    assert seq.desc.extra["prefix_hit"] is False and seq.desc.wire_start == 0
    assert list(cache[addr]) == [(seq.desc.model_id, seq.desc.prefix_hash)]  # reseeded, never poisoned again
    again, _ = node.fetch(addr, [11, 12, 13, 14, 15], prefix_tokens=3, prefix_cache=cache)
    assert again.desc.extra["prefix_hit"] is True


def test_eviction_forces_a_full_transfer_again(prefill_node):
    engine, addr = prefill_node
    cache: dict = {}
    node.fetch(addr, [11, 12, 13, 14, 15], prefix_tokens=3, prefix_cache=cache)
    s_hit = {}
    hit, _ = node.fetch(addr, [11, 12, 13, 14, 15], prefix_tokens=3, prefix_cache=cache, stats=s_hit)
    assert hit.desc.extra["prefix_hit"] is True
    cache.clear()  # eviction: the receiver no longer holds the prefix
    s_ev = {}
    evicted, _ = node.fetch(addr, [11, 12, 13, 14, 15], prefix_tokens=3, prefix_cache=cache, stats=s_ev)
    assert evicted.desc.extra["prefix_hit"] is False and evicted.desc.wire_start == 0
    assert s_ev["rx_bytes"] > s_hit["rx_bytes"]