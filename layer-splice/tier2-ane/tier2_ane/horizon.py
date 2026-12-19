"""Score past positions while the target verifies. Bind to its actual output, not a predicted branch."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

import numpy as np

WIDTH = 256
BANDS = 4
BIN_COUNT = WIDTH // BANDS


def verified(draft: Sequence[int], rows: Sequence[int], eos=()) -> tuple[int, ...]:
    """Return only the target's matching prefix and first correction or bonus, up to EOS."""
    if len(rows) != len(draft) + 1:
        raise ValueError('one target row per proposal plus a bonus is required')
    for i, token in enumerate(rows):
        if token in eos or i == len(draft) or token != draft[i]:
            return tuple(rows[:i + 1])
    raise AssertionError('missing bonus')


class Bank:
    """One resident fp16 tile per engine. Column zero is the most recent usable position."""

    def __init__(self, prompt: Sequence[int], shard: int = 0):
        self.tokens = tuple(prompt)
        self.weights = np.zeros((WIDTH, WIDTH), dtype=np.float16)
        self.candidates = {}
        end = len(self.tokens) - 3 - shard * WIDTH
        for col, pos in enumerate(range(end, max(-1, end - WIDTH), -1)):
            key = self.tokens[pos:pos + 2]
            self.candidates.setdefault(key, []).append((col, pos))
            for lag in range(min(BANDS, pos + 1)):
                row = lag * BIN_COUNT + self.tokens[pos - lag] % BIN_COUNT
                self.weights[row, col] = 1 << (BANDS - lag - 1)

    @staticmethod
    def query(suffix: Sequence[int]) -> np.ndarray:
        x = np.zeros(WIDTH, dtype=np.float16)
        for lag, token in enumerate(reversed(suffix[-BANDS:])):
            x[lag * BIN_COUNT + token % BIN_COUNT] = 1
        return x

    def pick(self, anchor, committed, scores, limit):
        if scores.shape != (WIDTH,) or not np.isfinite(scores).all():
            raise ValueError('invalid bank scores')
        if not committed or limit <= 0:
            return None
        best = None
        for col, pos in self.candidates.get((anchor, committed[0]), ()):
            start = pos + 1
            stop = start + len(committed)
            if stop >= len(self.tokens) or self.tokens[start:stop] != committed:
                continue
            score = int(scores[col])
            if best is None or score > best[0]:
                best = score, self.tokens[stop:stop + limit]
        return best


class Horizon:
    """Single decode owner. Each independent scorer can have at most one job in flight."""

    def __init__(self, engines):
        self.engines = engines
        self.pool = ThreadPoolExecutor(max_workers=len(engines), thread_name_prefix='horizon')
        self.pending = [None] * len(engines)
        self.current = None
        self.submitted = self.missed = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.pool.shutdown()
        for job in self.pending:
            if job is not None:
                job.result()

    def start(self, history):
        self.anchor = history[-1]
        ticket = [None] * len(self.engines)
        # Capture only four immutable IDs. Never read a mutable target cache on a worker.
        suffix = tuple(history[-BANDS:])
        for i, (_, project) in enumerate(self.engines):
            old = self.pending[i]
            if old is not None:
                if not old.done():
                    self.missed += 1
                    continue
                old.result()  # Surface faults even if the last result missed its deadline.
            self.pending[i] = ticket[i] = self.pool.submit(self._score, project, suffix)
            self.submitted += 1
        self.current = ticket
        return ticket

    @staticmethod
    def _score(project, suffix):
        return project(Bank.query(suffix))

    def finish(self, ticket, committed, limit):
        if ticket is not self.current:
            return ()
        self.current = None
        best = None
        for job, (bank, _) in zip(ticket, self.engines, strict=True):
            if job is None:
                continue
            if not job.done():
                self.missed += 1
                continue
            candidate = bank.pick(self.anchor, committed, job.result(), limit)
            if candidate and (best is None or candidate[0] > best[0]):
                best = candidate
        return best[1] if best else ()
