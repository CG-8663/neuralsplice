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


def test_flag_constants_match_abi():
    assert (worker_mlx.END_OF_SESSION, worker_mlx.EXPORT_KV, worker_mlx.VERIFY,
            worker_mlx.COMMIT, worker_mlx.RESET, worker_mlx.DRAFT) == (1, 4, 8, 16, 128, 32)


def test_np_dtype_map_covers_all_abi_codes():
    assert set(worker_mlx._NP_DTYPE) == {1, 2, 3, 4}
    assert worker_mlx._NP_DTYPE[2] == np.uint16 and worker_mlx._NP_DTYPE[3] == np.float32