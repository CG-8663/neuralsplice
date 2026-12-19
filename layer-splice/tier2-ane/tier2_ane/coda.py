"""Asynchronous page selection for a sparse target, never a substitute for dense attention."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import numpy as np

from .backend import NpuConductorBackend
from .horizon import WIDTH


def _matrix(rows, name):
    rows = np.asarray(rows, dtype=np.float32, order='C')
    if rows.ndim != 2 or rows.shape[1] != WIDTH or not len(rows):
        raise ValueError(f'{name} must have nonempty rows of width {WIDTH}')
    if not np.isfinite(rows).all() or np.max(np.abs(rows)) > np.finfo(np.float16).max:
        raise ValueError(f'{name} must be finite and within fp16 range')
    return rows


def _scores(keys, query):
    # Each contiguous inner sum has the same tree for one page or many. BLAS changes trees with shape.
    scores = np.zeros(len(keys), dtype=np.float32)
    for head in query:
        scores += np.maximum((keys * head).sum(axis=1), 0)
    return scores


def _best(pages, scores, k):
    return np.lexsort((pages, -scores))[:k]


def exact_topk(summaries, query, k):
    """The sparse target sums positive fp32 dots, breaks ties by age, and attends in page order."""
    keys = _matrix(summaries, 'summaries')
    scores = _scores(keys, _matrix(query, 'query'))
    return np.sort(_best(np.arange(len(keys)), scores, max(0, k)))


class _Bounds:
    """Compress the frozen keys once. Bound each omitted residual independently of the device."""

    def __init__(self, keys):
        keys = keys.astype(np.float64)
        # Sample across the full range of RoPE offsets. The proof does not require a good fit.
        sample = np.linspace(0, len(keys) - 1, min(64, len(keys)), dtype=int)
        self.basis, _ = np.linalg.qr(keys[sample].T)
        self.coeff = keys @ self.basis
        residual = keys - self.coeff @ self.basis.T
        # Even a serial fp32 score has <= 256 products, 255 adds and 256 head adds.
        # gamma(767) < 0.000046. Include fp64 reconstruction error and flushed subnormals.
        self.radius = np.linalg.norm(residual, axis=1) + 0.0001 * np.linalg.norm(keys, axis=1)

    def upper(self, shard, query):
        q = query.astype(np.float64)
        approx = (q @ self.basis) @ self.coeff[shard].T
        error = np.linalg.norm(q, axis=1)[:, None] * self.radius[shard]
        return np.maximum(approx + error, 0).sum(axis=0) + 1e-30


def _certify(keys, upper, query, nomination, k):
    # An arbitrary device error can only lower the initial cutoff and increase exact work.
    seed = np.argpartition(-nomination, k - 1)[:k]
    scores = _scores(keys[seed], query)
    uncertain = upper >= scores.min()
    uncertain[seed] = False
    extra = np.flatnonzero(uncertain)
    if len(extra):
        scores = np.concatenate((scores, _scores(keys[extra], query)))
        seed = np.concatenate((seed, extra))
    best = _best(seed, scores, k)
    return seed[best], scores[best], len(seed)


class Coda:
    """One immutable snapshot of complete pages. Rebuild on rewind or a new generation."""

    def __init__(self, backend: NpuConductorBackend, summaries, *, request, layer, group, generation):
        self.backend = backend
        self.keys = _matrix(summaries, 'summaries').copy()
        self.keys.flags.writeable = False
        self.bounds = _Bounds(self.keys)
        self.identity = (request, layer, group, generation)
        self.missed = self.last_rescored = 0
        self.pending = ()
        self.current = None

    def __enter__(self):
        tiles = (len(self.keys) + WIDTH - 1) // WIDTH
        count = min(self.backend.engines, tiles)
        if count < 1:
            raise ValueError('Coda requires at least one engine')
        self.shards = []
        with ExitStack() as stack:
            for engine in range(count):
                first = tiles * engine // count
                last = tiles * (engine + 1) // count
                projects = []
                for tile in range(first, last):
                    keys = self.keys[tile * WIDTH:(tile + 1) * WIDTH]
                    weights = np.zeros((WIDTH, WIDTH), dtype=np.float16)
                    weights[:, :len(keys)] = keys.T
                    projects.append(stack.enter_context(self.backend.resident(weights, engine, tile - first)))
                self.shards.append((slice(first * WIDTH, last * WIDTH), projects))
            self.pool = stack.enter_context(ThreadPoolExecutor(max_workers=count, thread_name_prefix='coda'))
            self.stack = stack.pop_all()
        return self

    def __exit__(self, *_):
        with self.stack:
            for job in self.pending:
                job.result()  # Surface even late device faults before releasing the programs.

    def _score(self, shard, projects, query, k):
        keys = self.keys[shard]
        scores = np.zeros(len(projects) * WIDTH, dtype=np.float32)
        for row in query.astype(np.float16):
            for i, project in enumerate(projects):
                raw = project(row)
                if raw.shape != (WIDTH,) or not np.isfinite(raw).all():
                    return None
                scores[i * WIDTH:(i + 1) * WIDTH] += np.maximum(raw, 0)
        upper = self.bounds.upper(shard, query)
        pages, exact, rescored = _certify(keys, upper, query, scores[:len(keys)], min(k, len(keys)))
        return pages + shard.start, exact, rescored

    def start(self, query, k):
        query = _matrix(query, 'query').copy()
        if len(query) > WIDTH or not 0 < k <= len(self.keys):
            raise ValueError('expected at most 256 heads and a positive page budget within the snapshot')
        self.current = None
        if not all(job.done() for job in self.pending):
            self.missed += 1
            return None
        for job in self.pending:
            job.result()
        self.query, self.k = query, k
        self.pending = tuple(self.pool.submit(self._score, *shard, query, k) for shard in self.shards)
        self.current = self.pending
        return self.current

    def finish(self, ticket, query, *, request, layer, group, generation):
        """Consume once, or return None for the original target selector. Never wait at a token boundary."""
        if ticket is None or ticket is not self.current:
            return None
        self.current = None
        if self.identity != (request, layer, group, generation):
            return None
        if not np.array_equal(self.query.view(np.uint32), np.asarray(query, dtype=np.float32).view(np.uint32)):
            return None
        if not all(job.done() for job in ticket):
            self.missed += 1
            return None
        results = [job.result() for job in ticket]
        if any(result is None for result in results):
            return None
        pages, scores, counts = zip(*results, strict=True)
        self.last_rescored = sum(counts)
        if len(pages) == 1:
            return np.sort(pages[0])
        candidates = np.concatenate(pages)
        return np.sort(candidates[_best(candidates, np.concatenate(scores), self.k)])
