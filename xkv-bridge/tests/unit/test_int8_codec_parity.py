"""INT8 KV codecs: bit parity with whole-tensor reference math, on any memory layout,
with temporaries that do not grow with the context."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from xkv import codecs, rope, tensor

SHAPE = (2, 7, 64)  # heads, tokens, head dim


@pytest.fixture(autouse=True)
def tiny_chunks(monkeypatch):
    """Several passes per tensor, so chunk boundaries are exercised."""
    monkeypatch.setattr(codecs, "CHUNK_VALUES", 96)


def _sample(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal(SHAPE) * 10.0 ** rng.integers(-3, 3, SHAPE)).astype(np.float32)
    x[1, 3] = 0.0  # an all-zero block has no scale
    return x


def _roundf(v: np.ndarray) -> np.ndarray:
    """C roundf; float64 holds any float32 plus 0.5 exactly."""
    w = v.astype(np.float64)
    return np.copysign(np.floor(np.abs(w) + 0.5), w)


def _ref_quantize(x: np.ndarray):
    """ggml quantize_row_q8_0_ref, one block at a time in float32."""
    blocks = np.ascontiguousarray(x).reshape(-1, 32)
    d = np.empty(len(blocks), np.float16)
    qs = np.empty(blocks.shape, np.int8)
    for i, block in enumerate(blocks):
        scale = np.max(np.abs(block)) / np.float32(127.0)
        inverse = np.float32(1.0) / scale if scale else np.float32(0.0)
        d[i] = scale
        qs[i] = _roundf(block * inverse)
    lead = (*x.shape[:-1], x.shape[-1] // 32)
    return d.reshape(lead), qs.reshape(*lead, 32)


def _ref_dequantize(d: np.ndarray, qs: np.ndarray) -> np.ndarray:
    out = d.astype(np.float32)[..., None] * qs.astype(np.float32)
    return out.reshape(*d.shape[:-1], d.shape[-1] * 32)


def _ref_hadamard(x: np.ndarray, n: int) -> np.ndarray:
    h = tensor.walsh_hadamard(n).astype(np.float64)
    chunks = np.ascontiguousarray(x).astype(np.float64).reshape(*x.shape[:-1], x.shape[-1] // n, n)
    return (chunks @ h.T).reshape(x.shape).astype(np.float32)


def test_q8_0_rounds_like_c_roundf_at_the_half_way_edges():
    below_half = np.nextafter(np.float32(0.5), np.float32(0))  # below_half + 0.5 == 1.0 in float32
    edges = [below_half, 0.5, np.nextafter(np.float32(0.5), np.float32(1)), 1.5, 2.5, 126.5]
    x = np.zeros((1, 32), np.float32)
    x[0, 0] = 127.0  # scale 1.0, so each code is roundf of the value itself
    x[0, 1 : 1 + 2 * len(edges)] = [s * v for v in edges for s in (1, -1)]
    _, qs = codecs.q8_0_quantize(x)
    assert qs[0, 0, 1:13].tolist() == [0, 0, 1, -1, 1, -1, 2, -2, 3, -3, 127, -127]


def test_q8_0_rounding_edges_match_gguf():
    quants = pytest.importorskip("gguf.quants")
    gguf = pytest.importorskip("gguf")
    x = np.zeros((1, 32), np.float32)
    x[0, 0] = 127.0
    x[0, 1] = np.nextafter(np.float32(0.5), np.float32(0))
    x[0, 2] = -x[0, 1]
    ref = quants.quantize(x, gguf.GGMLQuantizationType.Q8_0).tobytes()
    assert codecs.q8_0_pack(*codecs.q8_0_quantize(x)) == ref


@pytest.mark.parametrize("layout", ["contiguous", "transposed"])
def test_chunked_q8_0_matches_the_reference_math(layout):
    x = _sample()
    if layout == "transposed":  # (tokens, heads, dim) storage viewed as (heads, tokens, dim)
        x = np.ascontiguousarray(x.transpose(1, 0, 2)).transpose(1, 0, 2)
    d, qs = codecs.q8_0_quantize(x)
    want_d, want_qs = _ref_quantize(x)
    assert np.array_equal(d, want_d) and np.array_equal(qs, want_qs)
    got = codecs.q8_0_dequantize(d, qs)
    assert got.dtype == np.float32
    assert np.array_equal(got, _ref_dequantize(d, qs))


def test_q8_0_codecs_accept_read_only_wire_views():
    d, qs = codecs.q8_0_quantize(_sample())
    d2, qs2 = codecs.q8_0_unpack(bytes(codecs.q8_0_pack(d, qs)), SHAPE[:2], SHAPE[2])
    assert not qs2.flags.writeable
    assert np.array_equal(codecs.q8_0_dequantize(d2, qs2), _ref_dequantize(d, qs))
    wq, s, b = codecs.q8_0_to_mlx_affine8(d2, qs2, "f32")
    d3, qs3, exact = codecs.mlx_affine8_to_q8_0(wq, s, b, 32, "f32")
    assert exact and np.array_equal(d3, d) and np.array_equal(qs3, qs)


@pytest.mark.parametrize("layout", ["contiguous", "transposed"])
@pytest.mark.parametrize("encoding", [tensor.F32, tensor.F16, tensor.BF16, tensor.Q8_0])
def test_rotated_decode_matches_reference_and_leaves_the_source_alone(encoding, layout):
    x = _sample(1)
    t = tensor.encode(x, encoding, hadamard=32)
    if layout == "transposed":  # how ggml_state hands over a llama.cpp state
        for name, a in t.data.items():
            swap = (1, 0, *range(2, a.ndim))
            t.data[name] = np.ascontiguousarray(a.transpose(swap)).transpose(swap)
    before = {name: a.copy() for name, a in t.data.items()}
    plain = tensor.EncodedTensor(encoding, t.shape, data=before).decode()  # no rotation
    assert np.array_equal(t.decode(), _ref_hadamard(plain, 32))
    assert all(np.array_equal(t.data[name], a, equal_nan=False) for name, a in before.items())


@pytest.mark.parametrize("shape", [(64,), (7, 64), (2, 3, 4, 64), (2, 0, 64)])
def test_apply_hadamard_any_rank(shape):
    x = np.random.default_rng(3).standard_normal(shape).astype(np.float32)
    want = _ref_hadamard(x, 16)
    assert np.array_equal(tensor.apply_hadamard(x, 16), want)
    assert np.array_equal(tensor.apply_hadamard(x.copy(), 16, out=x), want)
    assert np.array_equal(x, want)


@pytest.mark.parametrize("scale_dtype", ["f32", "f16", "bf16"])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_affine8_dequantize_matches_the_reference_math(scale_dtype, group_size):
    rng = np.random.default_rng(4)
    heads, tokens, dim = 2, 5, 128
    wq = rng.integers(0, 2**32, (heads, tokens, dim // 4), dtype=np.uint32)
    sb_shape = (heads, tokens, dim // group_size)
    scales = codecs.round_to(rng.random(sb_shape).astype(np.float32), scale_dtype)
    biases = codecs.round_to(rng.standard_normal(sb_shape).astype(np.float32), scale_dtype)
    if scale_dtype == "bf16":
        scales, biases = codecs.f32_to_bf16_bits(scales), codecs.f32_to_bf16_bits(biases)
    else:
        dt = np.float16 if scale_dtype == "f16" else np.float32
        scales, biases = scales.astype(dt), biases.astype(dt)

    q = ((wq[..., None] >> (np.arange(4, dtype=np.uint32) * 8)) & 0xFF).reshape(heads, tokens, dim)
    assert np.array_equal(codecs.mlx_affine_unpack(wq, 8), q)
    assert np.array_equal(codecs.mlx_affine_pack(q, 8), wq)
    grouped = q.astype(np.float32).reshape(*sb_shape, group_size)
    s = codecs.scales_to_f32(scales, scale_dtype)[..., None]
    b = codecs.scales_to_f32(biases, scale_dtype)[..., None]
    want = codecs.round_to(codecs.round_to(s * grouped, scale_dtype) + b, scale_dtype)

    got = codecs.mlx_affine_dequantize(wq, scales, biases, group_size, 8, scale_dtype)
    assert got.dtype == np.float32 and np.array_equal(got, want.reshape(heads, tokens, dim))


def test_affine8_words_hold_the_q8_codes_little_end_first():
    d, qs = codecs.q8_0_quantize(_sample())
    wq, scales, biases = codecs.q8_0_to_mlx_affine8(d, qs, "f32")
    codes = (qs.astype(np.int32) + 128).reshape(*SHAPE[:2], SHAPE[2] // 4, 4)
    want = sum(codes[..., i].astype(np.uint32) << (8 * i) for i in range(4))
    assert wq.dtype == np.uint32 and np.array_equal(wq, want)
    assert np.array_equal(scales, d.astype(np.float32))
    assert np.array_equal(biases, -128.0 * d.astype(np.float32))


def _peak(fn) -> int:
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        fn()
        return tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()


def test_temporaries_do_not_scale_with_the_context(monkeypatch):
    """Peak allocation is the result plus a bounded pass, not copies of the tensor."""
    monkeypatch.setattr(codecs, "CHUNK_VALUES", 1 << 14)
    x = np.random.default_rng(5).standard_normal((2, 4096, 128)).astype(np.float32)
    d, qs = codecs.q8_0_quantize(x)
    rotated = tensor.EncodedTensor(tensor.Q8_0, x.shape, rope.HF, 64, {"d": d, "qs": qs})
    spare = 1 << 20  # 1 MiB of pass buffers and bookkeeping; x is 4 MiB
    assert _peak(lambda: codecs.q8_0_quantize(x)) < d.nbytes + qs.nbytes + spare
    assert _peak(lambda: codecs.q8_0_dequantize(d, qs)) < x.nbytes + spare
    assert _peak(rotated.decode) < x.nbytes + spare
