"""Unit test for TensorFold v1.4.7+ manifest entry in layersplice.adapters."""

from layersplice import adapters


def test_tensorfold_manifest_registered_in_layersplice_adapters():
    assert "tensorfold" in adapters.SPECS
    assert adapters.SPECS["tensorfold"]["manifest_only"] is True
