import numpy as np
import pytest

from xkv import rope
from xkv.tensor import BF16, F16, F32, Q8_0, apply_hadamard, encode, q8_0_to_mlx_affine, walsh_hadamard


def llama_permute(w, n_head):
    """llama.cpp conversion/llama.py:177-182 (aa16847d7c49), LlamaModel.permute."""
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def _angles(d, positions, theta):
    inv = theta ** (-np.arange(d // 2, dtype=np.float64) * 2.0 / d)
    ang = positions[:, None].astype(np.float64) * inv[None, :]
    return np.cos(ang), np.sin(ang)


def rope_split_half(x, positions, theta):
    c, s = _angles(x.shape[-1], positions, theta)
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate([a * c - b * s, a * s + b * c], axis=-1)


def rope_interleaved(x, positions, theta):
    c, s = _angles(x.shape[-1], positions, theta)
    a, b = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2], out[..., 1::2] = a * c - b * s, a * s + b * c
    return out


@pytest.mark.parametrize("d", [64, 128])
def test_permutation_matches_converter(d):
    rows = np.arange(3 * d)
    assert np.array_equal(
        llama_permute(rows, 3).reshape(3, d),
        np.tile(rope.ggml_llama_permutation(d), (3, 1)) + np.arange(3)[:, None] * d,
    )


def test_rope_commutes_with_the_permutation():
    rng = np.random.default_rng(4)
    k = rng.standard_normal((2, 7, 64))
    pos = np.arange(100, 107)
    p = rope.ggml_llama_permutation(64)
    assert np.allclose(rope_interleaved(k[..., p], pos, 1e4), rope_split_half(k, pos, 1e4)[..., p], atol=1e-12)


def test_attention_scores_survive_the_translation():
    rng = np.random.default_rng(5)
    q, k = rng.standard_normal((2, 64)), rng.standard_normal((2, 9, 64))
    pos = np.arange(9)
    p = rope.ggml_llama_permutation(64)
    k_ggml = rope_interleaved(k[..., p], pos, 1e4)
    k_hf = rope.to_hf_order(k_ggml, rope.GGML_LLAMA_PERMUTED)
    ref = rope_split_half(k, pos, 1e4)
    assert np.allclose(np.einsum("hd,hsd->hs", q, k_hf), np.einsum("hd,hsd->hs", q, ref), atol=1e-12)


@pytest.mark.parametrize("enc", [F32, F16, BF16])
def test_permuted_element_types_decode_to_identical_values(enc):
    x = np.random.default_rng(6).standard_normal((3, 5, 64)).astype(np.float32)
    assert np.array_equal(encode(x, enc, rope.GGML_LLAMA_PERMUTED).decode(), encode(x, enc).decode())


def test_hadamard_is_ggml_matrix_and_involution():
    h = walsh_hadamard(4)
    assert np.array_equal(h * 2, [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]])
    h64 = walsh_hadamard(64).astype(np.float64)
    assert np.allclose(h64 @ h64, np.eye(64), atol=1e-6)


def test_rotated_q8_0_decodes_to_the_unrotated_values():
    x = np.random.default_rng(7).standard_normal((3, 11, 64)).astype(np.float32)
    t = encode(x, Q8_0, rope.GGML_LLAMA_PERMUTED, hadamard=64)
    err = np.abs(t.decode() - x).max()
    assert 0 < err < 0.02 * np.abs(x).max()
    assert np.allclose(apply_hadamard(apply_hadamard(x, 64), 64), x, atol=1e-5)


def test_q8_0_passthrough_refuses_rotated_or_permuted_blocks():
    x = np.zeros((1, 2, 64), np.float32)
    with pytest.raises(ValueError):
        q8_0_to_mlx_affine(encode(x, Q8_0, rope.GGML_LLAMA_PERMUTED))
    with pytest.raises(ValueError):
        q8_0_to_mlx_affine(encode(x, Q8_0, hadamard=64))
    assert q8_0_to_mlx_affine(encode(x, Q8_0)).params["group_size"] == 32
