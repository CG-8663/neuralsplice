"""PagedBatch live serving path: certified shared-page gather per round."""

import numpy as np
import pytest

from xkv import paged_batch
from xkv.engines import vllm_paged
from xkv.tensor import F16

H, D, BS = 2, 64, 16


def layer(n_blocks, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_blocks, H, BS, 2 * D)).astype(np.float16)


def test_four_way_shared_prefix_end_to_end():
    # Live shape: four in-flight requests over one pool, identical 3-block
    # prefix, divergent 2-block tails — the multi-request gather the
    # mechanism serves.
    kv = layer(24, seed=11)
    pool = paged_batch.PagedBatch(kv, F16)
    shared = [3, 9, 14]
    tails = ([20, 4], [17, 22], [1, 11], [8, 15])
    seqs = [pool.open(shared + t, 80) for t in tails]
    assert seqs == [0, 1, 2, 3]

    got = pool.gather()
    assert sorted(got) == seqs
    for q, seq in enumerate(seqs):
        rk, rv = vllm_paged.gather(kv, shared + tails[q], 80, F16)
        k, v = got[seq]
        assert np.array_equal(k.data["x"], rk.data["x"])
        assert np.array_equal(v.data["x"], rv.data["x"])
    # The 3 shared prefix blocks crossed the fetch boundary once for the
    # whole batch; the pool's total is the physical floor (3 + 4*2).
    for block in shared:
        assert pool.fetches[block] == 1
    assert sum(pool.fetches.values()) == 11


def test_append_round_regathers_the_grown_prefix():
    # A decode round advanced every request one token: the next gather sees
    # the new length; a fresh pool's per-request gathers still match.
    kv = layer(24, seed=12)
    pool = paged_batch.PagedBatch(kv, F16)
    tables = [[0, 1, 7, 8], [0, 1, 9, 10], [0, 1, 11, 12], [0, 1, 13, 14]]
    seqs = [pool.open(t, 33) for t in tables]
    for s in seqs:
        pool.append(s, 15)  # 33 + 15 = 48, inside the same tail block
    got = pool.gather()
    for q, seq in enumerate(seqs):
        rk, rv = vllm_paged.gather(kv, tables[q], 48, F16)
        assert np.array_equal(got[seq][0].data["x"], rk.data["x"])
        assert np.array_equal(got[seq][1].data["x"], rv.data["x"])


def test_close_drops_the_request_and_empty_batch_gathers_empty():
    kv = layer(8, seed=13)
    pool = paged_batch.PagedBatch(kv, F16)
    seq = pool.open([0, 1], 32)
    pool.close(seq)
    assert pool.gather() == {}
    with pytest.raises(KeyError):
        pool.append(seq, 1)
    with pytest.raises(KeyError):
        pool.close(seq)


def test_open_validates_table_capacity():
    kv = layer(4, seed=14)
    pool = paged_batch.PagedBatch(kv, F16)
    with pytest.raises(ValueError):
        pool.open([0], 17)  # one block holds 16 tokens
    with pytest.raises(ValueError):
        pool.open([0], -1)
