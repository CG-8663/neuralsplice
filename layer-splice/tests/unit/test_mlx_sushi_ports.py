"""Unit tests for sushi v1.11.1 MLX port helpers (no model download)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from layersplice import mlx_sushi_ports as sp


def test_contiguous_range_matches_sushi_1294():
    assert sp.is_contiguous_range(())
    assert sp.is_contiguous_range((3,))
    assert sp.is_contiguous_range((0, 1, 2, 3))
    assert sp.is_contiguous_range((2, 3, 4))
    assert not sp.is_contiguous_range((0, 2))
    assert not sp.is_contiguous_range((0, 1, 3, 4))
    assert not sp.is_contiguous_range((2, 1))


def test_nax_crossover_threshold():
    assert sp.nax_min_m_for_bits(8) == 7
    assert sp.nax_min_m_for_bits(4) == 8
    assert not sp.prefer_nax_matmul(1, nax_hw=True)
    assert sp.prefer_nax_matmul(32, nax_hw=True)


def test_mtp_hidden_compaction_numpy():
    import numpy as np

    h = np.arange(24, dtype=np.float32).reshape(6, 1, 4)

    def row(hid, a, b):
        return hid[a:b]

    out, fast = sp.mtp_draft_batch_hidden(
        h, list(range(4)), step=1, reuse_hidden=False, row_factory=row, concat_rows=np.concatenate)
    assert fast and out.shape[0] == 4
    out2, fast2 = sp.mtp_draft_batch_hidden(
        h, [0, 2, 4], step=1, reuse_hidden=False, row_factory=row, concat_rows=np.concatenate)
    assert not fast2 and out2.shape[0] == 3


def test_nax_preference_requires_hardware_and_minimum_rows():
    for bits, minimum in ((4, 8), (8, 7)):
        assert not sp.prefer_nax_matmul(minimum, bits=bits, nax_hw=False)
        assert not sp.prefer_nax_matmul(minimum - 1, bits=bits, nax_hw=True)
        assert sp.prefer_nax_matmul(minimum, bits=bits, nax_hw=True)


def test_synthetic_bench_smoke():
    r = sp.bench_wide_greedy_argmax(iters=5)
    assert "skipped" in r or r.get("ms_per_greedy", 0) > 0
