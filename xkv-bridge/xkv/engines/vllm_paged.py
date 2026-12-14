"""vLLM paged KV layer (FlashAttention / FlashInfer) <-> EncodedTensor.

vllm-project/vllm 716091df5f0e: a layer's kv_cache is logically
[num_blocks, H_kv, block_size, 2*D], K in [..., :D] and V in [..., D:]
(vllm/v1/attention/backends/flash_attn.py:1351-1352, 1407). The physical
order (NHD or HND) is a stride permutation of that view, which numpy carries.
Token t of a sequence sits in block block_table[t // block_size] at offset
t % block_size (csrc/cache_kernels.cu:353-365). fp8 stores e4m3(x / scale) and
reads e4m3 * scale, with one scale per tensor or per head
(cache_kernels.cu:373-405, csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh:45-46).
K is post-RoPE in HF head-dim order (models/llama.py:228-232, 243-250).

bf16 caches arrive as uint16 bits and fp8 caches as uint8 codes: numpy has
neither type, so a connector views the torch tensor as int16 / uint8.
"""

from __future__ import annotations

import numpy as np

from .. import rope
from ..tensor import BF16, F8E4M3, F16, F32, EncodedTensor

_DTYPES = {F32: np.float32, F16: np.float16, BF16: np.uint16, F8E4M3: np.uint8}


def _scales(scale, h: int) -> np.ndarray:
    s = np.asarray(scale, dtype=np.float32).reshape(-1)
    if s.size not in (1, h):
        raise ValueError(f"fp8 scale must have 1 or {h} entries, got {s.size}")
    return np.broadcast_to(s, (h,)).copy()


def _token_index(block_table, n_tokens: int, block_size: int) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(n_tokens)
    blocks = np.asarray(block_table, dtype=np.int64)
    if len(blocks) * block_size < n_tokens:
        raise ValueError(f"{len(blocks)} blocks of {block_size} cannot hold {n_tokens} tokens")
    return blocks[t // block_size], t % block_size


def gather(
    kv_layer: np.ndarray,
    block_table,
    n_tokens: int,
    encoding: str,
    k_scale: float | np.ndarray = 1.0,
    v_scale: float | np.ndarray = 1.0,
):
    """One sequence's K and V from a paged layer, as [H_kv, n_tokens, D] tensors."""
    _, h, block_size, two_d = kv_layer.shape
    if kv_layer.dtype != _DTYPES[encoding]:
        raise TypeError(f"{encoding} cache must be {np.dtype(_DTYPES[encoding])}, got {kv_layer.dtype}")
    d = two_d // 2
    blk, off = _token_index(block_table, n_tokens, block_size)
    rows = kv_layer[blk, :, off, :].transpose(1, 0, 2)  # [H, S, 2D]
    out = []
    for part, scale in ((rows[..., :d], k_scale), (rows[..., d:], v_scale)):
        data = {"x": np.ascontiguousarray(part)}
        if encoding == F8E4M3:
            data["scale"] = _scales(scale, h)
        out.append(EncodedTensor(encoding, (h, n_tokens, d), rope.HF, 0, data))
    return out[0], out[1]


def scatter(k: EncodedTensor, v: EncodedTensor, kv_layer: np.ndarray, block_table) -> None:
    """Write K and V into the blocks of block_table, in the layer's own type.

    K and V must already be in that type, in HF order, without rotation; for
    fp8 their scales become the layer's k_scale / v_scale.
    """
    for t in (k, v):
        if t.dim_order != rope.HF or t.hadamard:
            raise ValueError("vLLM caches hold HF-order, unrotated K and V")
        if _DTYPES[t.encoding] != kv_layer.dtype:
            raise TypeError(f"cannot write {t.encoding} into a {kv_layer.dtype} cache")
    _, n, d = k.shape
    blk, off = _token_index(block_table, n, kv_layer.shape[2])
    kv_layer[blk, :, off, :d] = k.data["x"].transpose(1, 0, 2)
    kv_layer[blk, :, off, d:] = v.data["x"].transpose(1, 0, 2)
