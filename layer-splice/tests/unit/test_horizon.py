"""Late-bound proposals must never commit an unverified continuation."""

import sys
from pathlib import Path
from threading import Event

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tier2-ane'))
from tier2_ane.horizon import Bank, Horizon, verified  # noqa: E402


def test_one_projection_covers_rejection_and_bonus_branches():
    bank = Bank([11, 7, 8, 9, 40, 41, 11, 7, 8, 2, 50, 51, 11, 7, 3, 60, 61])
    query = bank.query([11, 7])
    scores = query @ bank.weights
    for rows, expected in [([3, 98, 99], (60, 61)), ([8, 2, 99], (50, 51)), ([8, 9, 40], (41, 11))]:
        committed = verified((8, 9), rows)
        assert bank.pick(7, committed, scores, 2)[1] == expected
    assert bank.pick(7, (8, 2, 99), scores, 2) is None


def test_recency_only_breaks_ties_and_hash_collision_is_not_an_anchor():
    bank = Bank([3, 7, 8, 21, 4, 7, 8, 22, 4, 71, 8, 23])
    for suffix, answer in [([3, 7], 21), ([4, 7], 22), ([7], 22)]:
        scores = bank.query(suffix) @ bank.weights
        assert bank.pick(7, (8,), scores, 1)[1] == (answer,)
    assert bank.pick(135, (8,), scores, 1) is None
    assert bank.pick(7, (8,), scores, 0) is None


def test_target_controls_eos_and_first_mismatch():
    assert verified((1, 2, 3), [1, 4, 3, 5]) == (1, 4)
    assert verified((1, 2, 3), [1, 2, 3, 4], {2}) == (1, 2)
    assert verified((), [9]) == (9,)
    with pytest.raises(ValueError):
        verified((1,), [1])


def test_late_engine_cannot_block_or_contaminate_next_round():
    release = Event()
    slow = Bank([7, 8, 77])
    fast = Bank([7, 8, 88])

    def delayed(x):
        assert release.wait(2)
        return x @ slow.weights

    with Horizon([(fast, lambda x: x @ fast.weights), (slow, delayed)]) as worker:
        try:
            ticket = worker.start([7])
            ticket[0].result(timeout=2)
            assert worker.finish(ticket, (8,), 1) == (88,)
            second = worker.start([12])
            assert second[1] is None
            release.set()
            ticket[1].result(timeout=2)
            second[0].result(timeout=2)
            assert worker.finish(second, (8,), 1) == ()
            assert worker.finish(ticket, (8,), 1) == ()
        finally:
            release.set()


def test_bank_shards_are_disjoint_and_preserve_context_at_the_boundary():
    prompt = list(range(530))
    first, second = Bank(prompt), Bank(prompt, shard=1)
    x = first.query([268, 269, 270, 271])
    assert first.pick(271, (272,), x @ first.weights, 3) is None
    assert second.pick(271, (272,), x @ second.weights, 3) == (15, (273, 274, 275))
    assert first.weights.dtype == np.float16
    assert first.pick(527, (528,), first.query([527]) @ first.weights, 4)[1] == (529,)


@pytest.mark.parametrize('older_first', [True, False])
def test_match_quality_beats_engine_order(older_first):
    newer = Bank([5, 4, 9, 23])
    older = Bank([6, 4, 9, 17])
    engines = [(newer, lambda x: x @ newer.weights), (older, lambda x: x @ older.weights)]
    with Horizon(engines[::-1] if older_first else engines) as worker:
        ticket = worker.start([6, 4])
        for job in ticket:
            job.result(timeout=2)
        assert worker.finish(ticket, (9,), 1) == (17,)


def test_projection_fault_is_not_reused_as_a_prediction():
    bank = Bank([1, 2, 3])
    with Horizon([(bank, lambda x: np.full(256, np.nan))]) as worker:
        ticket = worker.start([1])
        ticket[0].result(timeout=2)
        with pytest.raises(ValueError, match='score'):
            worker.finish(ticket, (2,), 1)
