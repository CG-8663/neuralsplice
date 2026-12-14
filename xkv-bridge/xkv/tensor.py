"""In-memory KV tensors: one layer's K or V for one sequence, [H_kv, S, D].

An EncodedTensor keeps the source engine's bytes (element type or blocks),
the head-dimension order, and any Hadamard rotation the source applied,
so a translation can pass blocks through untouched when the target can
hold them, and decode exactly when it cannot.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import codecs, rope

F32, F16, BF16, F8E4M3, Q8_0, MLX_AFFINE = "f32", "f16", "bf16", "f8e4m3", "q8_0", "mlx_affine"


def walsh_hadamard(n: int) -> np.ndarray:
    """llama.cpp ggml_gen_hadamard: orthonormal, symmetric, H @ H == I (float32)."""
    assert n & (n - 1) == 0
    h = np.zeros((n, n), dtype=np.float32)
    h[0, 0] = np.float32(1.0) / np.sqrt(np.float32(n))
    s = 1
    while s < n:
        h[s : 2 * s, :s] = h[:s, :s]
        h[:s, s : 2 * s] = h[:s, :s]
        h[s : 2 * s, s : 2 * s] = -h[:s, :s]
        s *= 2
    return h


def apply_hadamard(x: np.ndarray, n: int) -> np.ndarray:
    """y = H x on each contiguous chunk of n along the last axis (float64 accumulate)."""
    if n == 0:
        return x
    h = walsh_hadamard(n).astype(np.float64)
    shp = x.shape
    chunks = x.astype(np.float64).reshape(*shp[:-1], shp[-1] // n, n)
    return (chunks @ h.T).reshape(shp).astype(np.float32)


@dataclass
class EncodedTensor:
    encoding: str
    shape: tuple[int, ...]  # (H_kv, S, D)
    dim_order: str = rope.HF
    hadamard: int = 0  # chunk size of a Hadamard rotation the source applied, 0 = none
    data: dict[str, np.ndarray] = field(default_factory=dict)
    params: dict = field(default_factory=dict)  # mlx_affine: group_size, bits; f8: scale per head

    def decode(self) -> np.ndarray:
        """Exact float32 value of the stored bytes, in HF head-dim order, rotation removed."""
        e = self.encoding
        if e in (F32, F16):
            x = self.data["x"].astype(np.float32)
        elif e == BF16:
            x = codecs.bf16_bits_to_f32(self.data["x"])
        elif e == F8E4M3:
            x = codecs.f8e4m3_decode(self.data["x"]) * self.data["scale"][:, None, None]
        elif e == Q8_0:
            x = codecs.q8_0_dequantize(self.data["d"], self.data["qs"])
        elif e == MLX_AFFINE:
            p = self.params
            x = codecs.mlx_affine_dequantize(
                self.data["wq"], self.data["scales"], self.data["biases"], p["group_size"], p["bits"], p["scale_dtype"]
            )
        else:
            raise ValueError(e)
        x = x.reshape(self.shape)
        x = apply_hadamard(x, self.hadamard)  # H is its own inverse
        return rope.to_hf_order(x, self.dim_order)


def encode(x: np.ndarray, encoding: str, dim_order: str = rope.HF, hadamard: int = 0, **params) -> EncodedTensor:
    """Encode an HF-order float tensor [H, S, D] into an engine's order, rotation, and type.

    Lossy for f16/bf16/f8/quantized types and when a rotation is applied.
    """
    x = rope.from_hf_order(np.asarray(x, dtype=np.float32), dim_order)
    x = apply_hadamard(x, hadamard)
    t = EncodedTensor(encoding, tuple(x.shape), dim_order, hadamard, {}, dict(params))
    if encoding == F32:
        t.data["x"] = x
    elif encoding == F16:
        t.data["x"] = x.astype(np.float16)
    elif encoding == BF16:
        t.data["x"] = codecs.f32_to_bf16_bits(x)
    elif encoding == F8E4M3:
        scale = np.asarray(params.get("scale", np.ones(x.shape[0])), dtype=np.float32)
        t.data["scale"] = scale
        t.data["x"] = codecs.f8e4m3_encode(x / scale[:, None, None])
    elif encoding == Q8_0:
        t.data["d"], t.data["qs"] = codecs.q8_0_quantize(x)
    elif encoding == MLX_AFFINE:
        raise ValueError("produce mlx_affine with mx.quantize or q8_0_to_mlx_affine")
    else:
        raise ValueError(encoding)
    return t


def q8_0_to_mlx_affine(t: EncodedTensor, scale_dtype: str = "f32") -> EncodedTensor:
    """Pass Q8_0 blocks into MLX affine-8 (group 32). With f32 scales MLX
    dequantizes to ggml's exact values.

    Only valid when the blocks are in HF order and unrotated: the MLX cache
    holds K in HF order and applies no rotation.
    """
    assert t.encoding == Q8_0
    if t.dim_order != rope.HF or t.hadamard:
        raise ValueError("Q8_0 blocks are permuted or Hadamard-rotated; decode and requantize instead")
    wq, s, b = codecs.q8_0_to_mlx_affine8(t.data["d"], t.data["qs"], scale_dtype)
    return EncodedTensor(
        MLX_AFFINE,
        t.shape,
        rope.HF,
        0,
        {"wq": wq, "scales": s, "biases": b},
        {"group_size": codecs.QK8_0, "bits": 8, "scale_dtype": scale_dtype},
    )
