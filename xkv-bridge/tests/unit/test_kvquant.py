"""Quantized-KV format metadata + lossless verifier bridge tests."""

import numpy as np
import pytest

from xkv import codecs, kvquant


def test_formats_registry_complete():
    assert set(kvquant.FORMATS) == {"bf16", "e4m3", "q8_0", "mlx_affine8"}
    assert kvquant.FORMATS["bf16"].lossless and kvquant.FORMATS["q8_0"].lossless is False


def test_bf16_bit_parity_and_slab():
    x = np.array([[1.0, -2.5, 0.0, np.inf]], dtype=np.float32)
    r = kvquant.verify(x, "bf16")
    assert r.bit_parity and r.slab_aligned and r.ok()
    assert r.slab_bytes == x.size * 2


def test_e4m3_codes_roundtrip():
    x = np.array([[1.0, 2.0, -448.0, 0.0]], dtype=np.float32)
    r = kvquant.verify(x, "e4m3")
    assert r.bit_parity and r.slab_aligned


def test_q8_0_slab_alignment():
    x = np.ones((2, 3, 64), dtype=np.float32)  # 64 = 2 blocks of 32
    r = kvquant.verify(x, "q8_0")
    assert r.slab_aligned
    assert r.slab_bytes == 2 * 3 * 2 * codecs.Q8_0_BLOCK_BYTES


def test_q8_0_parity_only_on_exact_values():
    exact = np.zeros((1, 32), dtype=np.float32)
    exact[0, :4] = [4.0, -8.0, 0.0, 127.0]
    assert kvquant.verify(exact, "q8_0").bit_parity
    inexact = np.full((1, 32), 1.0 / 3.0, dtype=np.float32)
    assert kvquant.verify(inexact, "q8_0").bit_parity is False


def test_unknown_format_raises():
    with pytest.raises(KeyError):
        kvquant.verify(np.ones((1, 4), dtype=np.float32), "nope")