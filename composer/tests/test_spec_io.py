"""The spec_io pricing, pruning and prefetch units (Joshua directive)."""

import pytest

from hccomposer.spec_io import Branch, IoModel, marginal_cold_experts, plan_prefetch, prune

IO = IoModel(bytes_per_expert=1_000, read_bandwidth_bps=2_000, fetch_latency_s=0.0)  # 0.5 s per cold expert


def branch(bid, acceptance, depth, experts, parent=None):
    return Branch(branch_id=bid, parent_id=parent, acceptance=acceptance, depth=depth, experts=tuple(experts))


def test_io_cost_is_bytes_over_bandwidth_plus_latency():
    assert IO.cost(0) == 0.0
    assert IO.cost(2) == pytest.approx(2 * 0.5)
    lat = IoModel(bytes_per_expert=1_000, read_bandwidth_bps=2_000, fetch_latency_s=0.1)
    assert lat.cost(1) == pytest.approx(0.5 + 0.1)


def test_marginal_prices_only_newly_needed_cold_experts():
    e1, e2 = (0, 1), (0, 2)
    branches = [branch(1, 0.9, 4, (e1,)), branch(2, 0.5, 4, (e1, e2))]
    marginal = marginal_cold_experts(branches, resident=lambda e: False)
    assert marginal[1] == {e1}          # best branch pays for e1
    assert marginal[2] == {e2}          # e1 already fetched for branch 1: free here
    resident = {e1: True, e2: False}
    marginal = marginal_cold_experts(branches, resident)
    assert marginal[1] == set()         # resident: free
    assert marginal[2] == {e2}


def test_prune_drops_negative_expected_value():
    e1, e2 = (0, 1), (0, 2)
    # Branch 1: 0.9 * 4 - 1 * 0.5 = 3.1 -> keep. Branch 2: 0.1 * 1 - 1 * 0.5 = -0.4 -> drop.
    branches = [branch(1, 0.9, 4, (e1,)), branch(2, 0.1, 1, (e2,))]
    kept = prune(branches, resident=lambda e: False, io=IO, min_value=0.0)
    assert [b.branch_id for b in kept] == [1]


def test_prune_keeps_ancestors_of_survivors():
    # Child priced well, parent priced poorly: the parent is the child's prefix and survives.
    e = (0, 1)
    parent = branch(1, 0.05, 1, (e,))
    child = branch(2, 0.95, 6, (e,), parent=1)
    kept = prune([parent, child], resident=lambda e: False, io=IO, min_value=0.0)
    assert {b.branch_id for b in kept} == {1, 2}


def test_prune_min_value_boundary_is_inclusive():
    e = (0, 1)
    # Value exactly 0.0: 0.5 * 1 - 1 * 0.5 = 0.0 -> kept at min_value 0.0, dropped above it.
    b = branch(1, 0.5, 1, (e,))
    assert [x.branch_id for x in prune([b], lambda e: False, IO, min_value=0.0)] == [1]
    assert prune([b], lambda e: False, IO, min_value=0.01) == ()


def test_prefetch_orders_by_branch_score_dedups_and_caps():
    e1, e2, e3 = (0, 1), (0, 2), (1, 3)
    branches = [branch(1, 0.2, 2, (e3,)), branch(2, 0.9, 3, (e1, e2)), branch(3, 0.4, 2, (e2, e3))]
    assert plan_prefetch(branches, lambda e: False, max_in_flight=10) == (e1, e2, e3)
    assert plan_prefetch(branches, lambda e: False, max_in_flight=2) == (e1, e2)
    assert plan_prefetch(branches, {e1: True}, max_in_flight=10) == (e2, e3)
    assert plan_prefetch(branches, lambda e: False, max_in_flight=0) == ()


def test_branch_rejects_impossible_values():
    with pytest.raises(ValueError):
        branch(1, 1.5, 1, ())
    with pytest.raises(ValueError):
        branch(1, 0.5, -1, ())
    with pytest.raises(ValueError):
        IoModel(bytes_per_expert=0, read_bandwidth_bps=1.0)
