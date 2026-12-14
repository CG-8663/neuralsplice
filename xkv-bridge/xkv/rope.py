"""Head-dimension orders of cached post-RoPE K.

XKV's canonical K order is the HuggingFace checkpoint order: the order of
the rows of k_proj in the original model. An engine that rotates with the
checkpoint's own RoPE convention caches K in that order already (MLX,
vLLM). llama.cpp's converter permutes the Q/K rows of Llama-family
checkpoints from split-half (NeoX) to interleaved pairs, and its graph then
rotates adjacent pairs (rope type NORM). The cached K is therefore the
canonical K under one fixed permutation per head:

    k_ggml[2 j + h] = k_hf[h * D/2 + j],   j < D/2, h in {0, 1}

Because the permutation is the same for every token and for Q, attention
scores are unchanged; translating K between the two orders is lossless for
any element encoding that is applied per element.
"""

from __future__ import annotations

import numpy as np

HF = "hf"
GGML_LLAMA_PERMUTED = "ggml_llama_permuted"


def ggml_llama_permutation(head_dim: int) -> np.ndarray:
    """Index array p with k_ggml = k_hf[..., p] (convert_hf_to_gguf LlamaModel.permute)."""
    assert head_dim % 2 == 0
    half = head_dim // 2
    return np.arange(head_dim).reshape(2, half).T.reshape(head_dim)


def to_hf_order(k: np.ndarray, dim_order: str) -> np.ndarray:
    if dim_order == HF:
        return k
    if dim_order == GGML_LLAMA_PERMUTED:
        p = ggml_llama_permutation(k.shape[-1])
        out = np.empty_like(k)
        out[..., p] = k
        return out
    raise ValueError(f"unknown dim order {dim_order!r}")


def from_hf_order(k: np.ndarray, dim_order: str) -> np.ndarray:
    if dim_order == HF:
        return k
    if dim_order == GGML_LLAMA_PERMUTED:
        return k[..., ggml_llama_permutation(k.shape[-1])]
    raise ValueError(f"unknown dim order {dim_order!r}")
