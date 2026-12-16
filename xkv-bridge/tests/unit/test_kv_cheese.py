import random

import numpy as np
import pytest

from xkv.kv_cheese import DualDelta, Group, SparsePrefix


def group(value, address=(1, 0)):
    return Group(np.array(address), np.array([value]), np.array([value]), np.array([value]), 1, 1, 1)


def test_both_delta_updates_use_the_intended_memory():
    controller = DualDelta(2, 1, 1, 1)
    a, b = group(2), group(4)
    controller.observe(a)
    controller.observe(b)
    np.testing.assert_array_equal(controller.observation, [[4, 0]])
    controller.commit([a, b])
    np.testing.assert_array_equal(controller.removals, [[3, 0]])
    controller.commit([group(6, (0, 1))])
    np.testing.assert_array_equal(controller.removals, [[3, 6]])
    np.testing.assert_array_equal(controller.observation, [[4, 0]])


def test_controller_storage_stays_fixed_across_arrival_and_eviction():
    controller = DualDelta(2, 1, 1, 1)
    shape = controller.observation.shape, controller.removals.shape, controller.summaries.shape
    for step in range(4096):
        candidate = group(step % 13, (0, 1))
        controller.observe(candidate)
        controller.commit([candidate])
    assert (controller.observation.shape, controller.removals.shape, controller.summaries.shape) == shape
    assert sum(a.nbytes for a in vars(controller).values() if isinstance(a, np.ndarray)) == (4 + 64) * 4


def test_default_retains_all_and_never_reprefills_equal_prefix():
    cache = SparsePrefix(protected_prompt=0)
    submitted = []

    def extend(suffix, start, visible):
        submitted.append((len(suffix), start, len(visible)))
        return range(start, start + len(suffix)), ()

    prompt = list(range(512))
    assert cache.resume(prompt, extend) == 0
    assert cache.evict(99) == ()
    assert cache.resume(prompt, extend) == 512
    assert len(cache.visible()) == 512
    assert submitted == [(512, 0, 0)]


@pytest.mark.parametrize('seed', range(12))
def test_sparse_policy_reuses_logical_prefix_and_submits_only_new_tokens(seed):
    randomizer = random.Random(seed)
    controller = DualDelta(2, 1, 1, 1)
    cache = SparsePrefix(8, controller, lambda groups, *_: [g.value[0] for _, g in groups])
    tokens = [randomizer.randrange(50000) for _ in range(513)]
    values = randomizer.sample(range(64), 64)
    observations = [group(value) for value in values]
    submitted = []

    def extend(suffix, start, visible):
        submitted.append((tuple(suffix), start, visible))
        return range(2000 + start, 2000 + start + len(suffix)), observations if start < 512 else ()

    assert cache.resume(tokens[:512], extend) == 0
    reclaimed = cache.evict(100)
    dropped = set(sorted(range(1, 60), key=values.__getitem__)[:35])
    expected = tuple((i, 2000 + i) for i in range(512) if i // 8 not in dropped)
    assert set(reclaimed) == {2000 + i for i in range(512) if i // 8 in dropped}
    assert cache.visible() == expected
    assert cache.evict(100) == ()
    assert cache.resume(tokens, extend) == 512
    assert cache.visible() == (*expected, (512, 2512))
    assert submitted == [(tuple(tokens[:512]), 0, ()), ((tokens[512],), 512, expected)]
    altered = tokens.copy()
    altered[8 * min(dropped)] ^= 1
    with pytest.raises(ValueError, match='logical prefix'):
        cache.resume(altered, extend)
    assert len(submitted) == 2


def test_protects_a_partial_prompt_group_and_preserves_chunk_boundaries():
    controller = DualDelta(2, 1, 1, 1)
    cache = SparsePrefix(9, controller, lambda groups, *_: [g.value[0] for _, g in groups])
    tokens = list(range(512))

    def extend(suffix, start, _visible):
        end = start + len(suffix)
        return range(start, end), [group(i) for i in range(start // 8, end // 8)]

    cache.resume(tokens[:7], extend)
    assert cache.evict(100) == ()
    cache.resume(tokens, extend)
    reclaimed = cache.evict(100)
    assert reclaimed[0] == 16
    assert tuple(position for position, _ in cache.visible())[-32:] == tuple(range(480, 512))


def test_duplicate_and_already_live_slots_do_not_change_the_prefix():
    cache = SparsePrefix(0)
    cache.resume([1], lambda *_: ([19], ()))
    for invalid in ([20, 20], [19, 20]):
        with pytest.raises(ValueError, match="slot"):
            cache.resume([1, 2, 3], lambda *_, slots=invalid: (slots, ()))
        assert cache.visible() == ((0, 19),)
    assert cache.resume([1, 2, 3], lambda *_: ([20, 21], ())) == 1


def test_negative_rounds_are_invalid_even_before_a_boundary():
    with pytest.raises(ValueError, match="rounds"):
        SparsePrefix(0).evict(-1)


def test_bad_scores_leave_both_the_view_and_removal_memory_unchanged():
    controller = DualDelta(2, 1, 1, 1)
    cache = SparsePrefix(0, controller, lambda groups, *_: [float("nan")] * len(groups))
    tokens = range(512)
    cache.resume(tokens, lambda *_: (tokens, [group(1)] * 64))
    with pytest.raises(ValueError, match="finite"):
        cache.evict(100)
    assert cache.visible() == tuple(enumerate(tokens))
    np.testing.assert_array_equal(controller.removals, [[0, 0]])
