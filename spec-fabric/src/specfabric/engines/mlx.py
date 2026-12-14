"""MLX family (omarchy-mlx, oMLX, mlx-serve) adapter.

These servers speak the same /completion + logprobs wire family as
llama.cpp, so the wire code is shared with the reference adapter. The
registry keeps the HTTP family "planned" until a live round trip
against a fleet /completion endpoint lands. The LOCAL transport (same
class, `open_verify` with a checkpoint dir) is LIVE under the
"mlx-local" descriptor — flipped by the 2026-12-13 receipts.
"""

from __future__ import annotations

from .base import Transport
from .llamacpp import LlamaCppAdapter


class MlxHttpAdapter(LlamaCppAdapter):
    """Same wire, different vendor family. No engine-specific surface."""

    def open_draft(self, endpoint: str, transport: Transport, n_vocab: int, fingerprint: int,
                   depth: int = 4):
        if transport is not Transport.HTTP:
            raise ValueError(f"mlx family has no {transport.value} draft transport yet")
        return super().open_draft(endpoint, Transport.HTTP, n_vocab, fingerprint, depth)

    def open_verify(self, endpoint: str, transport: Transport, n_vocab: int, fingerprint: int):
        if transport is Transport.LOCAL:
            from ..adapters import MlxVerifyGreedy

            # endpoint is a local HF/mlx model directory, not a URL
            return MlxVerifyGreedy(endpoint, n_vocab, fingerprint)
        if transport is not Transport.HTTP:
            raise ValueError(f"mlx family has no {transport.value} verify transport yet")
        return super().open_verify(endpoint, Transport.HTTP, n_vocab, fingerprint)
