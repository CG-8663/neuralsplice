"""Coda (arXiv:2612.22688) send-side tests: evicted-only coalesced DMA
byte-parity, and the LPT mixed draft-verify scheduler's lossless + balance
invariants. Hardware-free — the DMA wire is modeled as numpy slicing, and
byte parity between coalesced and per-page transfer is the contract."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from xkv.coda import (PAGE_BYTES, StepModel, coalesce_evicted_dma,
                      lpt_mixed_schedule, net_fetch_time, request_net_fetch)


# -- evicted-only coalesced DMA --------------------------------------------

def _arena(n_pages, seed=3):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=n_pages * PAGE_BYTES, dtype=np.uint8)


def _transfer_per_page(arena, pages):
    out = bytearray()
    for p in pages:
        out += bytes(arena[p * PAGE_BYTES:(p + 1) * PAGE_BYTES])
    return bytes(out)


def _transfer_coalesced(arena, segments):
    out = bytearray()
    for seg in segments:
        out += bytes(arena[seg.first_page * PAGE_BYTES:
                           (seg.first_page + seg.n_pages) * PAGE_BYTES])
    return bytes(out)


def test_coalesced_dma_is_byte_identical_to_per_page():
    arena = _arena(64)
    evicted = [3, 4, 5, 9, 17, 18, 40]
    segs = coalesce_evicted_dma(evicted, pages_per_segment=4)
    assert _transfer_coalesced(arena, segs) == _transfer_per_page(arena, evicted)


def test_only_evicted_pages_transfer():
    arena = _arena(32)
    evicted = [2, 3]
    segs = coalesce_evicted_dma(evicted, pages_per_segment=4)
    assert [(s.first_page, s.n_pages) for s in segs] == [(2, 2)]
    assert all(seg.n_bytes <= 4 * PAGE_BYTES for seg in segs)


def test_resident_pages_break_the_run():
    # a resident page at 13 means page 14 starts a fresh run, not a
    # continuation of [10..12]
    segs = coalesce_evicted_dma([10, 11, 12, 14, 15], pages_per_segment=4)
    assert [(s.first_page, s.n_pages) for s in segs] == [(10, 3), (14, 2)]


def test_runs_cap_at_the_segment_size():
    evicted = list(range(9))
    segs = coalesce_evicted_dma(evicted, pages_per_segment=4)
    assert [(s.first_page, s.n_pages) for s in segs] == \
        [(0, 4), (4, 4), (8, 1)]


def test_unsorted_input_is_sorted_and_deduped():
    segs = coalesce_evicted_dma([5, 4, 5, 6], pages_per_segment=8)
    assert [(s.first_page, s.n_pages) for s in segs] == [(4, 3)]


def test_empty_eviction_set_transfers_nothing():
    assert coalesce_evicted_dma([], pages_per_segment=4) == []


def test_segment_constants_match_coda():
    assert PAGE_BYTES == 16 * 1024


# -- LPT mixed draft-verify scheduling --------------------------------------

def _loads(schedule):
    loads = []
    for step in schedule:
        loads.append(sum(step_net.get(r, 0.0) for r in step["verify"]))
    return loads


def test_every_request_verifies_exactly_once():
    net = {f"r{i}": float(10 + i) for i in range(12)}
    schedule = lpt_mixed_schedule(net, gamma=3)
    assert len(schedule) == 4
    verified = [r for step in schedule for r in step["verify"]]
    assert sorted(verified) == sorted(net)
    assert len(verified) == len(set(verified))


def test_schedule_is_deterministic():
    net = {f"r{i}": float(7 * (i % 5) + 3) for i in range(15)}
    a = lpt_mixed_schedule(net, gamma=2)
    b = lpt_mixed_schedule(net, gamma=2)
    assert a == b


def test_lpt_beats_round_robin_on_imbalanced_fetch():
    # one monster request plus many small ones: round-robin puts the
    # monster in step 0 among peers, LPT isolates it on the emptiest bin
    net = {"monster": 100.0}
    net.update({f"small{i}": 1.0 for i in range(9)})
    gamma = 2
    lpt = lpt_mixed_schedule(net, gamma=gamma)

    def max_load(schedule):
        worst = 0.0
        for s in schedule:
            load = sum(net[r] for r in s["verify"])
            worst = max(worst, load)
        return worst

    rr = []
    keys = list(net)
    for s in range(gamma + 1):
        rr.append({"verify": [keys[(s + i) % len(keys)]
                              for i in range(s, len(keys), gamma + 1)]})
    assert max_load(lpt) <= max_load(rr)


def test_lpt_max_load_is_the_largest_job_floor():
    net = {"monster": 100.0, "a": 1.0, "b": 1.0}
    schedule = lpt_mixed_schedule(net, gamma=2)
    worst = max(sum(net[r] for r in s["verify"]) for s in schedule)
    assert worst == 100.0  # the monster sits alone; a and b share a bin


def test_lpt_gamma_validation_and_empty():
    with pytest.raises(ValueError):
        lpt_mixed_schedule({"r": 1.0}, gamma=0)
    assert lpt_mixed_schedule({}, gamma=3) == \
        [{"step": s, "verify": []} for s in range(4)]


# -- latency model -----------------------------------------------------------

def test_net_fetch_time_scales_with_traffic_and_bandwidth():
    assert net_fetch_time(2 * PAGE_BYTES, PAGE_BYTES, 0.0) == \
        pytest.approx(2.0)
    with pytest.raises(ValueError):
        net_fetch_time(1, 0)


def test_step_model_fixed_cost_cancels_in_the_delta():
    model = StepModel(fixed_s=0.001, draft_s_per_sparse_page=2e-6,
                      verify_s_per_token_ctx=3e-9)
    gamma, ctx, sparse = 7, 8192, 4
    delta = model.verify_s(gamma + 1, ctx) - model.draft_s(sparse)
    assert delta == pytest.approx(3e-9 * (gamma + 1) * ctx - 2e-6 * sparse)
    nf = request_net_fetch(evicted_bytes=PAGE_BYTES, gamma=gamma, ctx=ctx,
                           sparse_pages=sparse,
                           link_bytes_per_s=PAGE_BYTES, model=model)
    assert nf == pytest.approx(1.0 - delta)
