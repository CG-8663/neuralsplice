"""Frozen-trunk rank-64 KVBridge (xkv/deep_kv.py): the spec as executable tests."""

import numpy as np
import pytest

from xkv.deep_kv import (
    SPEC_RANK,
    FrozenTrunkError,
    FrozenTrunkKVBridge,
    LoopGeometry,
    RankProjector,
)

# 40 expanded layers; physical [8, 16) re-run 4 passes -> loop block
# covers expanded [8, 40) and the whole model is physical (hi == n_layers).
LOOPED = LoopGeometry(n_layers=40, loop_start=8, loop_end=16, loop_count=4)
ELASTIC = LoopGeometry(n_layers=40)            # no loop: expanded == physical


def proj(rank, src, dst, seed=0):
    rng = np.random.default_rng(seed)
    return RankProjector(rng.normal(size=(src, rank)), rng.normal(size=(rank, dst)))


def test_geometry_rejects_a_degenerate_or_negative_loop():
    with pytest.raises(ValueError, match="loop_start < loop_end"):
        LoopGeometry(n_layers=40, loop_start=16, loop_end=8, loop_count=2)
    with pytest.raises(ValueError, match="loop_count"):
        LoopGeometry(n_layers=40, loop_count=-1)
    with pytest.raises(ValueError, match="n_layers"):
        LoopGeometry(n_layers=0)


def test_physical_layer_maps_each_pass_to_its_physical_layer():
    # Pass p of physical layer j sits at expanded j + p*8.
    table = {8: 8, 9: 9, 15: 15, 16: 8, 23: 15, 24: 8, 31: 15, 32: 8, 39: 15}
    for expanded, physical in table.items():
        assert LOOPED.physical_layer(expanded) == physical


def test_physical_layer_is_identity_outside_and_without_a_loop():
    assert LOOPED.physical_layer(0) == 0
    assert LOOPED.physical_layer(7) == 7
    assert ELASTIC.physical_layer(39) == 39
    one_pass = LoopGeometry(n_layers=40, loop_start=8, loop_end=16, loop_count=1)
    assert not one_pass.is_looped
    assert one_pass.physical_layer(20) == 20


def test_physical_layer_refuses_out_of_range():
    with pytest.raises(ValueError, match="outside"):
        LOOPED.physical_layer(40)
    with pytest.raises(ValueError, match="outside"):
        LOOPED.physical_layer(-1)


def test_projector_holds_the_declared_rank_and_dims():
    p = proj(SPEC_RANK, 128, 64)
    assert p.rank == SPEC_RANK and p.src_dim == 128 and p.dst_dim == 64


def test_projector_refuses_a_rank_above_min_dim_and_bad_factors():
    with pytest.raises(ValueError, match="rank"):
        proj(65, 64, 128)
    with pytest.raises(ValueError, match="ranks disagree"):
        RankProjector(np.zeros((8, 4)), np.zeros((5, 8)))
    with pytest.raises(ValueError, match="finite"):
        RankProjector(np.full((8, 4), np.nan), np.zeros((4, 8)))


def test_projector_converts_list_factors_at_construction():
    p = RankProjector([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], [[1.0, 0.5], [0.0, 1.0]])
    assert (p.rank, p.src_dim, p.dst_dim) == (2, 3, 2)
    np.testing.assert_allclose(p.apply([[1.0, 2.0, 3.0]]), [[4.0, 7.0]])


def test_projector_factors_cannot_change_after_validation():
    src_p, src_q = np.eye(2, dtype=np.float32), np.eye(2, dtype=np.float32)
    p = RankProjector(src_p, src_q)
    src_p[:] = np.nan                             # the caller's arrays are not ours
    src_q[:] = np.nan
    for factor in (p.p, p.q):
        with pytest.raises(ValueError, match="read-only"):
            factor[:] = np.nan
    np.testing.assert_array_equal(p.apply(np.ones((1, 2), np.float32)), [[1.0, 1.0]])


@pytest.mark.parametrize(("p", "q"), [
    (np.zeros((3, 2)), np.zeros((2, 2))),
    (np.zeros((3, 2)), np.eye(2)),
    (np.ones((3, 2)), np.zeros((2, 2))),
])
def test_projector_refuses_an_all_zero_factor(p, q):
    with pytest.raises(ValueError, match="all zero"):
        RankProjector(p, q)


def test_bridge_refuses_a_projector_that_disagrees_with_the_trunk():
    with pytest.raises(ValueError, match="head_dim"):
        FrozenTrunkKVBridge(LOOPED, k_proj=proj(SPEC_RANK, 64, 64), trunk_head_dim=128)
    with pytest.raises(ValueError, match="head_dim_v"):
        FrozenTrunkKVBridge(LOOPED, v_proj=proj(SPEC_RANK, 64, 64), trunk_head_dim_v=128)


def test_read_projects_k_and_v_on_the_last_axis_only():
    rng = np.random.default_rng(1)
    k, v = rng.normal(size=(3, 5, 128)), rng.normal(size=(3, 5, 128))
    kp, vp = proj(SPEC_RANK, 128, 64, seed=2), proj(SPEC_RANK, 128, 64, seed=3)
    b = FrozenTrunkKVBridge(LOOPED, k_proj=kp, v_proj=vp,
                            trunk_head_dim=128, trunk_head_dim_v=128)
    k_out, v_out = b.read(24, k, v)
    np.testing.assert_allclose(k_out, k @ (kp.p @ kp.q))
    np.testing.assert_allclose(v_out, v @ (vp.p @ vp.q))
    assert k_out.shape == v_out.shape == (3, 5, 64)


def test_read_never_touches_the_trunk_arrays():
    rng = np.random.default_rng(4)
    k, v = rng.normal(size=(2, 7, 128)), rng.normal(size=(2, 7, 128))
    k0, v0 = k.copy(), v.copy()
    b = FrozenTrunkKVBridge(LOOPED, k_proj=proj(SPEC_RANK, 128, 64),
                            trunk_head_dim=128, trunk_head_dim_v=128)
    k_out, v_out = b.read(30, k, v)
    np.testing.assert_array_equal(k, k0)          # inputs bit-identical
    np.testing.assert_array_equal(v, v0)
    assert not np.shares_memory(k_out, k)         # outputs are the drafter's
    np.testing.assert_array_equal(v_out, v)       # no V projector: same values
    assert not np.shares_memory(v_out, v)         # but a copy, not an alias


def test_write_and_append_are_refused_unconditionally():
    b = FrozenTrunkKVBridge(ELASTIC)
    with pytest.raises(FrozenTrunkError, match="poisons"):
        b.write(0, np.zeros((1, 1, 4)))
    with pytest.raises(FrozenTrunkError):
        b.append(0, np.zeros((1, 1, 4)))


def test_read_validates_the_expanded_range_even_without_projectors():
    with pytest.raises(ValueError, match="outside"):
        FrozenTrunkKVBridge(ELASTIC).read(40, np.zeros((1, 1, 4)), np.zeros((1, 1, 4)))


def test_projection_is_deterministic():
    rng = np.random.default_rng(5)
    k = rng.normal(size=(2, 4, 128))
    b = FrozenTrunkKVBridge(ELASTIC, k_proj=proj(SPEC_RANK, 128, 64, seed=6),
                            trunk_head_dim=128)
    first, _ = b.read(3, k, k)
    second, _ = b.read(3, k, k)
    np.testing.assert_array_equal(first, second)


def test_expanded_kv_slots_do_not_collapse_loop_passes():
    geometry = LoopGeometry(n_layers=48, loop_start=6, loop_end=18, loop_count=3)
    bridge = FrozenTrunkKVBridge(geometry)
    cache = [np.full((1, 1, 4), i, dtype=np.float32) for i in range(48)]
    for expanded in range(48):
        slot = bridge.kv_slot(expanded)
        assert slot == expanded
        k, v = bridge.read(expanded, cache[slot], -cache[slot])
        np.testing.assert_array_equal(k, cache[expanded])
        np.testing.assert_array_equal(v, -cache[expanded])
        k[...] = -999
        assert cache[expanded][0, 0, 0] == expanded
    assert bridge.physical_layer(30) == 6
    assert bridge.kv_slot(30) == 30
    assert bridge.physical_layer(42) == 18
    assert bridge.kv_slot(42) == 42


@pytest.mark.parametrize("kwargs", [
    {"n_layers": 10, "loop_start": 2, "loop_end": 6, "loop_count": 3},
    {"n_layers": 48, "loop_count": 3},
    {"n_layers": 48, "loop_start": 6, "loop_end": 18},
    {"n_layers": 48.5},
])
def test_impossible_or_incomplete_geometry_is_refused(kwargs):
    with pytest.raises(ValueError):
        LoopGeometry(**kwargs)
