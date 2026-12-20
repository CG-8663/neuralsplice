"""Unit test for the YASAKANI manifest entry in layersplice.adapters.

YASAKANI is an external OpenAI/Anthropic-compatible HTTP engine
(yasakani-dev/yasakani, Apache-2.0, source builds only — the prebuilt
Windows DLLs are never fetched). Like mtplx and tensorfold it registers
manifest-only: discovery surfaces it to the composer/router but no LSP1
worker binary is spawned for it, and speculation stays in-engine."""

from layersplice import adapters


def test_yasakani_manifest_registered_in_layersplice_adapters():
    assert "yasakani" in adapters.SPECS
    assert adapters.SPECS["yasakani"]["manifest_only"] is True
