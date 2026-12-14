"""Headless unit tests for worker_mlx pure surfaces (blueprint 5/10)."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from layersplice import worker_mlx


class _FakeCache:
    def __init__(self):
        self.trimmed = []

    def is_trimmable(self):
        return True

    def trim(self, n):
        self.trimmed.append(n)


class _UntrimmableCache:
    def __init__(self):
        self.trimmed = []

    def is_trimmable(self):
        return False

    def trim(self, n):
        self.trimmed.append(n)


def test_commit_trims_only_trimmable():
    a, b = _FakeCache(), _UntrimmableCache()
    worker_mlx._commit_trim(np.array([3], dtype=np.uint32), [a, b])
    assert a.trimmed == [3] and b.trimmed == []


class _StateCache:
    """Untrimmable cache carrying the ArraysCache state components."""

    def __init__(self):
        self.cache = ["k0"]
        self.left_padding = [0]
        self.lengths = [1]

    def is_trimmable(self):
        return False


def _append(cache, n):
    cache.cache.extend(f"k{i}" for i in range(n))
    cache.lengths = [len(cache.cache)]


def test_untrim_ledger_noops_when_all_trimmable():
    """A dense worker (only trimmable caches) must ignore COMMIT/RESET."""
    ledger = worker_mlx._UntrimLedger([_FakeCache(), _FakeCache()])
    ledger.note(4)
    ledger.rollback(2)
    ledger.rollback(0xFFFFFFFF)
    assert ledger.pos == 0 and ledger.snaps == {}


def test_untrim_ledger_pre_first_forward_reset_is_noop():
    """RESET before the first note finds no snaps; there is nothing to roll."""
    ledger = worker_mlx._UntrimLedger([_StateCache()])
    ledger.rollback(0xFFFFFFFF)
    assert ledger.pos == 0


def test_untrim_ledger_restores_boundary_snapshot():
    c = _StateCache()
    ledger = worker_mlx._UntrimLedger([c])
    ledger.note(3)
    _append(c, 3)  # forward writes state the snapshot must not alias
    ledger.note(2)
    _append(c, 2)
    assert ledger.pos == 5 and sorted(ledger.snaps) == [0, 3]
    ledger.rollback(2)
    assert c.cache == ["k0", "k0", "k1", "k2"] and c.lengths == [4]
    assert ledger.pos == 3
    assert sorted(ledger.snaps) == [0, 3]  # forward snaps kept; pos-0 kept
    ledger.rollback(0xFFFFFFFF)
    assert c.cache == ["k0"] and ledger.pos == 0


def test_untrim_ledger_commit_zero_is_noop():
    """COMMIT(0) targets the live position; pos is never a snap key."""
    ledger = worker_mlx._UntrimLedger([_StateCache()])
    ledger.note(3)
    ledger.rollback(0)
    assert ledger.pos == 3


def test_untrim_ledger_missing_checkpoint_raises():
    import pytest

    ledger = worker_mlx._UntrimLedger([_StateCache()])
    ledger.note(3)
    with pytest.raises(KeyError):
        ledger.rollback(2)  # pos 1 is mid-forward: never a checkpoint


def test_flag_constants_match_abi():
    assert (worker_mlx.END_OF_SESSION, worker_mlx.EXPORT_KV, worker_mlx.VERIFY,
            worker_mlx.COMMIT, worker_mlx.RESET, worker_mlx.DRAFT) == (1, 4, 8, 16, 128, 32)


def test_np_dtype_map_covers_all_abi_codes():
    assert set(worker_mlx._NP_DTYPE) == {1, 2, 3, 4}
    assert worker_mlx._NP_DTYPE[2] == np.uint16 and worker_mlx._NP_DTYPE[3] == np.float32