"""llama.cpp — the reference engine adapter (wire status: live).

Wraps the existing wire adapters; no new wire code. Draft and verify
over HTTP (/completion with n_probs), draft over the SF1 socket (the
persistent proxy), verify over the native C++ verifier.
"""

from __future__ import annotations

from ..adapters import LlamaCppDraft, LlamaCppVerifyGreedy, SockDraftProxy
from .base import Transport


class LlamaCppAdapter:
    """Reference EngineAdapter: llama.cpp over HTTP and SF1."""

    def open_draft(self, endpoint: str, transport: Transport, n_vocab: int, fingerprint: int,
                   depth: int = 4) -> LlamaCppDraft | SockDraftProxy:
        if transport is Transport.SF1_TCP:
            host, port = endpoint.rsplit(":", 1)
            return SockDraftProxy(host, int(port), n_vocab, fingerprint, depth=depth)
        if transport is Transport.HTTP:
            return LlamaCppDraft(endpoint, n_vocab, fingerprint, depth=depth)
        raise ValueError(f"llamacpp has no {transport.value} draft transport")

    def open_verify(self, endpoint: str, transport: Transport, n_vocab: int,
                    fingerprint: int) -> LlamaCppVerifyGreedy:
        if transport is Transport.HTTP:
            return LlamaCppVerifyGreedy(endpoint, n_vocab, fingerprint)
        raise ValueError(f"llamacpp has no {transport.value} verify transport")
