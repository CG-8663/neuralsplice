"""Element and block codecs for KV tensors.

Every codec works on the last axis (the head dimension). Decoders return
float32, which holds every value of every supported encoding exactly.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- bfloat16


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """Round float32 to bfloat16 (nearest, ties to even); returns uint16 bits."""
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    nan = np.isnan(x)
    rounding = ((bits >> 16) & 1) + np.uint32(0x7FFF)
    out = ((bits + rounding) >> 16).astype(np.uint16)
    out[nan] = 0x7FC0
    return out


def bf16_bits_to_f32(b: np.ndarray) -> np.ndarray:
    return (np.asarray(b, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


# ------------------------------------------------------- float8 e4m3fn
# OCP FP8 E4M3 ("fn": finite, no infinities). Bias 7, max 448,
# NaN = S.1111.111, subnormals m * 2**-9.


def _e4m3_table() -> np.ndarray:
    t = np.empty(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if code & 0x80 else 1.0
        e = (code >> 3) & 0xF
        m = code & 0x7
        if e == 0xF and m == 0x7:
            t[code] = np.nan
        elif e == 0:
            t[code] = sign * m * 2.0**-9
        else:
            t[code] = sign * (1.0 + m / 8.0) * 2.0 ** (e - 7)
    return t


E4M3_TABLE = _e4m3_table()
# Non-negative finite codes in increasing value order (0x00..0x7E).
_E4M3_POS = E4M3_TABLE[:0x7F]


def f8e4m3_decode(codes: np.ndarray) -> np.ndarray:
    return E4M3_TABLE[np.asarray(codes, dtype=np.uint8)]


def f8e4m3_encode(x: np.ndarray) -> np.ndarray:
    """float32 -> e4m3fn codes, nearest with ties to even mantissa.

    Finite magnitudes above 448 saturate to +-448 and NaN stays NaN, as in
    vLLM's cache writes (__NV_SATFINITE, csrc/quantization/w8a8/fp8/nvidia/
    quant_utils.cuh:226, 270 at 716091df). A plain torch cast gives NaN instead.
    """
    x = np.asarray(x, dtype=np.float32)
    mag = np.abs(x)
    hi = np.clip(np.searchsorted(_E4M3_POS, mag, side="left"), 0, 0x7E)
    lo = np.clip(hi - 1, 0, 0x7E)
    d_hi = np.abs(_E4M3_POS[hi] - mag)
    d_lo = np.abs(mag - _E4M3_POS[lo])
    pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((hi & 1) == 0))
    code = np.where(pick_hi, hi, lo).astype(np.uint8)
    code[np.isnan(x)] = 0x7F
    return code | (np.signbit(x).astype(np.uint8) << 7)


# ------------------------------------------------------------- GGML Q8_0
# block_q8_0 { ggml_half d; int8_t qs[32]; }  -> 34 bytes per 32 values.
QK8_0 = 32
Q8_0_BLOCK = np.dtype([("d", "<f2"), ("qs", "i1", (QK8_0,))])
Q8_0_BLOCK_BYTES = Q8_0_BLOCK.itemsize


def q8_0_quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ggml quantize_row_q8_0_ref: returns (d float16 [..., nb], qs int8 [..., nb, 32])."""
    x = np.asarray(x, dtype=np.float32)
    assert x.shape[-1] % QK8_0 == 0, "Q8_0 needs the last axis to be a multiple of 32"
    blocks = x.reshape(*x.shape[:-1], x.shape[-1] // QK8_0, QK8_0)
    amax = np.max(np.abs(blocks), axis=-1)
    d = (amax / np.float32(127.0)).astype(np.float32)
    with np.errstate(divide="ignore"):
        idv = np.where(d != 0, np.float32(1.0) / d, np.float32(0.0)).astype(np.float32)
    v = blocks * idv[..., None]
    # roundf: half away from zero.
    qs = (np.sign(v) * np.floor(np.abs(v) + np.float32(0.5))).astype(np.int8)
    return d.astype(np.float16), qs


def q8_0_dequantize(d: np.ndarray, qs: np.ndarray) -> np.ndarray:
    """ggml dequantize_row_q8_0: y = GGML_FP16_TO_FP32(d) * qs (float32)."""
    out = np.asarray(d, np.float16).astype(np.float32)[..., None] * qs.astype(np.float32)
    return out.reshape(*out.shape[:-2], out.shape[-2] * QK8_0)


def q8_0_pack(d: np.ndarray, qs: np.ndarray) -> bytes:
    nb = int(np.prod(d.shape))
    rec = np.empty(nb, dtype=Q8_0_BLOCK)
    rec["d"] = d.reshape(nb)
    rec["qs"] = qs.reshape(nb, QK8_0)
    return rec.tobytes()


def q8_0_unpack(buf: bytes | memoryview, lead_shape: tuple[int, ...], dim: int):
    nb = int(np.prod(lead_shape)) * (dim // QK8_0)
    rec = np.frombuffer(buf, dtype=Q8_0_BLOCK, count=nb)
    d = rec["d"].reshape(*lead_shape, dim // QK8_0)
    qs = rec["qs"].reshape(*lead_shape, dim // QK8_0, QK8_0)
    return d, qs


# ---------------------------------------------------------- MLX affine
# mx.quantize(w, group_size, bits) -> (wq uint32, scales, biases)
# w ~= scales * q + biases per group; q packed little-end-first into uint32.


def mlx_affine_pack(q: np.ndarray, bits: int) -> np.ndarray:
    per = 32 // bits
    q = np.asarray(q, dtype=np.uint32)
    q = q.reshape(*q.shape[:-1], q.shape[-1] // per, per)
    shifts = np.arange(per, dtype=np.uint32) * bits
    return np.bitwise_or.reduce(q << shifts, axis=-1).astype(np.uint32)


def mlx_affine_unpack(wq: np.ndarray, bits: int) -> np.ndarray:
    per = 32 // bits
    shifts = np.arange(per, dtype=np.uint32) * bits
    q = (np.asarray(wq, dtype=np.uint32)[..., None] >> shifts) & np.uint32((1 << bits) - 1)
    return q.reshape(*q.shape[:-2], q.shape[-2] * per)


def scales_to_f32(a: np.ndarray, scale_dtype: str) -> np.ndarray:
    """Stored MLX scales/biases (float32, float16, or bfloat16 bits) as float32."""
    return bf16_bits_to_f32(a) if scale_dtype == "bf16" else np.asarray(a).astype(np.float32)


def round_to(x: np.ndarray, scale_dtype: str) -> np.ndarray:
    if scale_dtype == "f16":
        return x.astype(np.float16).astype(np.float32)
    if scale_dtype == "bf16":
        return bf16_bits_to_f32(f32_to_bf16_bits(x))
    return x.astype(np.float32)


def mlx_affine_dequantize(wq, scales, biases, group_size: int, bits: int, scale_dtype: str) -> np.ndarray:
    """mx.dequantize arithmetic: round(round(s * q) + b), each step rounded to the scale dtype."""
    q = mlx_affine_unpack(wq, bits).astype(np.float32)
    q = q.reshape(*q.shape[:-1], q.shape[-1] // group_size, group_size)
    s = scales_to_f32(scales, scale_dtype)[..., None]
    b = scales_to_f32(biases, scale_dtype)[..., None]
    out = round_to(round_to(s * q, scale_dtype) + b, scale_dtype)
    return out.reshape(*out.shape[:-2], out.shape[-2] * group_size)


def q8_0_to_mlx_affine8(d: np.ndarray, qs: np.ndarray, scale_dtype: str):
    """Q8_0 blocks as MLX affine-8, group 32: q_u = q + 128, s = d, b = -128 d.

    The blocks convert back byte for byte (mlx_affine8_to_q8_0) for f32 and
    f16 scales. Dequantized values equal ggml's d * q only for f32 scales:
    d * q_u needs up to 19 significant bits, which f16 arithmetic rounds.
    """
    if scale_dtype not in ("f32", "f16"):
        raise ValueError("bfloat16 scales would round the float16 Q8_0 scale")
    d32 = np.asarray(d, dtype=np.float16).astype(np.float32)
    bias = -128.0 * d32
    if scale_dtype == "f16" and np.any(np.abs(bias) > 65504.0):
        raise ValueError("Q8_0 scale too large for a float16 MLX bias")
    qu = (qs.astype(np.int16) + 128).astype(np.uint32)
    qu = qu.reshape(*qu.shape[:-2], qu.shape[-2] * QK8_0)
    np_dt = np.float32 if scale_dtype == "f32" else np.float16
    return mlx_affine_pack(qu, 8), d32.astype(np_dt), bias.astype(np_dt)


def mlx_affine8_to_q8_0(wq, scales, biases, group_size: int, scale_dtype: str):
    """Exact inverse of q8_0_to_mlx_affine8 when every group has b == -128 s
    and s is a float16 value. Otherwise requantizes with ggml's rule; returns
    (d, qs, exact)."""
    s = scales_to_f32(scales, scale_dtype)
    b = scales_to_f32(biases, scale_dtype)
    s16 = s.astype(np.float16)
    exact = bool(np.all(b == -128.0 * s) and np.all(s16.astype(np.float32) == s) and group_size % QK8_0 == 0)
    if exact:
        q = mlx_affine_unpack(wq, 8).astype(np.int16) - 128
        q = q.reshape(*q.shape[:-1], q.shape[-1] // QK8_0, QK8_0).astype(np.int8)
        return np.repeat(s16, group_size // QK8_0, axis=-1), q, True
    d, q = q8_0_quantize(mlx_affine_dequantize(wq, scales, biases, group_size, 8, scale_dtype))
    return d, q, False
