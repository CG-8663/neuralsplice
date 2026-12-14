"""SpecFabricRoute: per-request composed decode for a serving surface.

The session layer (verify_server.py) speaks SF1 over sockets between a
DraftClient and a VerifyServer. A serving front end (the Splice OpenAI
server) does not want a socket per request — it wants one object it
constructs at startup and calls per request. This route wraps the same
protocol path (DraftEngine.propose -> make_verdict -> emitted_tokens)
in-process, so the losslessness gate is identical code to the wired
session: same verdicts, same dedup discipline, same vocab check.

Usage:

    route = SpecFabricRoute(
        draft=LlamaCppDraft("http://draft:8144", n_vocab, fp),
        verify=MlxVerifyGreedy("/path/to/target-4bit", n_vocab, fp),
        depth=6,
    )
    token_ids = route.generate(prompt_ids, max_tokens=256)

The verify engine keeps a persistent KV cache, so back-to-back
generate() calls resynchronize on the new prompt automatically (the
engine trims to the shared prefix, usually position 0).
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .adapters import DraftEngine, VerifyEngine, make_verdict
from .protocol import DraftStep, VerifyVerdict
from .sampling import emitted_tokens


@dataclass(frozen=True, slots=True)
class RouteStep:
    """One spec-decode round, exposed for metrics/logging."""

    step_id: int
    step: DraftStep
    verdict: VerifyVerdict
    emitted: tuple[int, ...]


@dataclass(slots=True)
class RouteResult:
    tokens: list[int]
    steps: int
    accepted: int
    proposed: int
    wall_s: float

    @property
    def tokens_per_s(self) -> float:
        return len(self.tokens) / self.wall_s if self.wall_s > 0 else 0.0

    @property
    def acceptance(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0


class SpecFabricRoute:
    """In-process asymmetric speculative decode over the SF1 contracts.

    `draft` and `verify` are any engines implementing the adapters.py
    protocols — llama.cpp over HTTP, an SF1 socket proxy, an in-process
    mlx model, or the reference engines the tests use.
    """

    def __init__(
        self,
        draft: DraftEngine,
        verify: VerifyEngine,
        mode: str = "greedy",
        depth: int = 4,
        seed: int = 1234,
    ) -> None:
        if draft.vocab != verify.vocab:
            raise ValueError(
                f"draft/verify vocab mismatch: {draft.vocab} vs {verify.vocab}"
            )
        self._draft = draft
        self._verify = verify
        self._mode = mode
        self._depth = depth
        self._seed = seed

    def generate(
        self,
        prompt: Sequence[int],
        max_tokens: int,
        on_step: Callable[[RouteStep], bool | None] | None = None,
    ) -> RouteResult:
        """Decode up to max_tokens greedily/sampled-exactly; returns the
        emitted token ids plus acceptance/timing counters."""

        context = list(prompt)
        out: list[int] = []
        rng = random.Random(self._seed).random
        started = time.monotonic()
        accepted = proposed = step_id = 0
        while len(out) < max_tokens:
            step = self._draft.propose(context, self._depth, step_id=step_id)
            verdict = make_verdict(step, self._verify, self._mode, rng, context)
            # A step can emit depth+1 tokens (full accept plus bonus); the
            # max_tokens cap still holds — committed prefix only.
            emitted = emitted_tokens(step.tokens, verdict)[: max_tokens - len(out)]
            context.extend(emitted)
            out.extend(emitted)
            accepted += verdict.n_accept
            proposed += len(step.tokens)
            if on_step is not None and on_step(
                RouteStep(step_id, step, verdict, tuple(emitted))
            ) is False:
                break
            step_id += 1
        return RouteResult(
            tokens=out,
            steps=step_id + 1,
            accepted=accepted,
            proposed=proposed,
            wall_s=time.monotonic() - started,
        )
