"""Check certified page selection against the sparse target, including adversarial device scores."""

import sys
from contextlib import contextmanager
from pathlib import Path
from threading import Event

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tier2-ane'))
from tier2_ane.coda import Coda, exact_topk  # noqa: E402

CTX = dict(request='a', layer=2, group=1, generation=4)


class Projection:
    engines = 2

    def __init__(self, pause=None):
        self.pause = pause
        self.loads = []

    @contextmanager
    def resident(self, weights, engine, slot):
        self.loads.append((engine, slot))

        def score(q):
            if self.pause:
                assert self.pause.wait(3)
            # Wrong sign and cross-device bias must not decide membership.
            return -(q @ weights) + 8 * engine

        yield score


def ready(selector, query, k):
    ticket = selector.start(query, k)
    for job in ticket:
        job.result(timeout=3)
    return ticket


@pytest.mark.parametrize('pages', [256, 512, 1024])
def test_arbitrary_device_error_cannot_change_topk(pages):
    rng = np.random.default_rng(7)
    keys = rng.standard_normal((pages, 256), dtype=np.float32)
    q = rng.standard_normal((4, 256), dtype=np.float32)
    backend = Projection()
    with Coda(backend, keys, **CTX) as c:
        for query in [q, -q]:
            ticket = ready(c, query, 16)
            np.testing.assert_array_equal(c.finish(ticket, query, **CTX), exact_topk(keys, query, 16))
        assert len(backend.loads) == pages // 256


def test_positive_part_and_cross_engine_ties_preserve_age_and_skip_certified_cold_pages():
    keys = np.zeros((520, 256), np.float32)
    keys[[5, 7, 512], 0] = 1
    keys[513, 0] = -1
    query = np.zeros((2, 256), np.float32)
    query[:, 0] = [2, -3]
    np.testing.assert_array_equal(exact_topk(keys, query, 2), [5, 513])
    with Coda(Projection(), keys, **CTX) as c:
        t = ready(c, query, 2)
        np.testing.assert_array_equal(c.finish(t, query, **CTX), [5, 513])
    with Coda(Projection(), -keys, **CTX) as c:
        t = ready(c, -query[:1], 1)
        np.testing.assert_array_equal(c.finish(t, -query[:1], **CTX), [5])


def test_certified_exclusion_with_high_scoring_nominee():
    keys = np.zeros((16, 256), np.float32)
    keys[3, 0] = 2
    query = np.ones((1, 256), np.float32)

    class Matvec:
        engines = 1

        @contextmanager
        def resident(self, weights, engine, slot):
            yield lambda q: q @ weights

    with Coda(Matvec(), keys, **CTX) as c:
        ticket = ready(c, query, 1)
        np.testing.assert_array_equal(c.finish(ticket, query, **CTX), [3])
        assert c.last_rescored == 1


@pytest.mark.parametrize('field', [*CTX, 'query'])
def test_wrong_identity_or_one_ulp_query_change_invalidates_result(field):
    query = np.ones((1, 256), np.float32)
    with Coda(Projection(), query, **CTX) as c:
        ticket = ready(c, query, 1)
        ctx = dict(CTX)
        if field == 'query':
            query[0, 0] = np.nextafter(np.float32(1), np.float32(2))
        else:
            ctx[field] = 99
        assert c.finish(ticket, query, **ctx) is None
        assert c.finish(ticket, query, **CTX) is None


def test_late_score_cannot_block_or_leak_into_next_round():
    query = np.ones((1, 256), np.float32)
    release = Event()
    with Coda(Projection(release), query, **CTX) as c:
        try:
            ticket = c.start(query, 1)
            assert c.finish(ticket, query, **CTX) is None
            assert c.start(query, 1) is None
        finally:
            release.set()
        for job in ticket:
            job.result(timeout=3)
        t = ready(c, query, 1)
        assert c.finish(ticket, query, **CTX) is None
        np.testing.assert_array_equal(c.finish(t, query, **CTX), [0])


def test_nonfinite_and_wrong_width_inputs_fail_closed():
    with pytest.raises(ValueError, match='finite'):
        Coda(Projection(), np.full((1, 256), np.nan), **CTX)
    with Coda(Projection(), np.ones((1, 256)), **CTX) as c, pytest.raises(ValueError, match='width'):
        c.start(np.zeros(256), 1)
