import numpy as np
import pytest

from xkv import codecs, rope, wire
from xkv.engines import vllm_paged
from xkv.tensor import BF16, F8E4M3, F16, encode

torch = pytest.importorskip("torch")

H, D, BS, NB = 2, 64, 16, 12
TORCH = {F16: torch.float16, BF16: torch.bfloat16, F8E4M3: torch.float8_e4m3fn}
NUMPY_VIEW = {F16: (torch.float16, np.float16), BF16: (torch.int16, np.uint16), F8E4M3: (torch.uint8, np.uint8)}


def vllm_layer(encoding, nhd):
    """A layer as vLLM allocates it: logical (B, H, N, 2D), physical NHD or HND."""
    shape = (NB, BS, H, 2 * D) if nhd else (NB, H, BS, 2 * D)
    if encoding == F8E4M3:  # torch 2.4 cannot fill float8 on CPU; the bytes are the same
        layer = torch.zeros(shape, dtype=torch.uint8).view(torch.float8_e4m3fn)
    else:
        layer = torch.zeros(shape, dtype=TORCH[encoding])
    return layer.permute(0, 2, 1, 3) if nhd else layer


def as_numpy(kv_cache, encoding):
    tview, nview = NUMPY_VIEW[encoding]
    return kv_cache.view(tview).numpy().view(nview)


def reshape_and_cache_flash(key, value, kv_cache, slot_mapping, k_scale, v_scale):
    """flash_attn.py:1407 view + cache_kernels.cu:353-365 slot split + quant_utils.cuh:270 SATFINITE."""
    key_cache, value_cache = kv_cache.transpose(1, 2).split(D, dim=-1)
    for t, slot in enumerate(slot_mapping):
        if slot < 0:
            continue
        b, o = divmod(int(slot), BS)
        for cache, x, s in ((key_cache, key[t], k_scale), (value_cache, value[t], v_scale)):
            y = torch.from_numpy(x / s[:, None]).clamp(-448.0, 448.0) if cache.dtype == torch.float8_e4m3fn else x
            cache[b, o] = torch.as_tensor(y).to(cache.dtype)


def sequence(n, seed):
    rng = np.random.default_rng(seed)
    return tuple(rng.standard_normal((n, H, D)).astype(np.float32) * 40 for _ in range(2))


def slots(table, n):
    t = np.arange(n)
    return np.asarray(table)[t // BS] * BS + t % BS


def heads_first(x, encoding):
    return torch.from_numpy(x).to(TORCH[encoding]).to(torch.float32).numpy().transpose(1, 0, 2)


@pytest.mark.parametrize("encoding", [F16, BF16])
@pytest.mark.parametrize("nhd", [True, False])
def test_gather_reads_what_vllm_wrote(encoding, nhd):
    n, table = 37, [7, 2, 9]
    k, v = sequence(n, 1)
    layer = vllm_layer(encoding, nhd)
    one = np.ones(H, np.float32)
    reshape_and_cache_flash(k, v, layer, np.concatenate([slots(table, n), [-1]]), one, one)
    gk, gv = vllm_paged.gather(as_numpy(layer, encoding), table, n, encoding)
    assert gk.shape == (H, n, D) and gk.dim_order == rope.HF
    assert np.array_equal(gk.decode(), heads_first(k, encoding))
    assert np.array_equal(gv.decode(), heads_first(v, encoding))


@pytest.mark.parametrize("per_head", [False, True])
def test_fp8_gather_is_codes_times_scale(per_head):
    k_scale = np.array([0.5, 2.0] if per_head else [0.5, 0.5], np.float32)
    v_scale = np.array([1.0, 0.125] if per_head else [0.25, 0.25], np.float32)
    n, table = 20, [3, 0]
    k, v = sequence(n, 2)
    k[0, 0, 0] = 1e6
    layer = vllm_layer(F8E4M3, True)
    reshape_and_cache_flash(k, v, layer, slots(table, n), k_scale, v_scale)
    scales = (k_scale, v_scale) if per_head else (0.5, 0.25)
    gk, gv = vllm_paged.gather(as_numpy(layer, F8E4M3), table, n, F8E4M3, *scales)
    want_k = codecs.f8e4m3_decode(codecs.f8e4m3_encode(k / k_scale[:, None])) * k_scale[:, None]
    assert np.array_equal(gk.decode(), want_k.transpose(1, 0, 2))
    assert gk.decode()[0, 0, 0] == 448.0 * 0.5
    assert np.array_equal(gv.data["scale"], v_scale)


@pytest.mark.parametrize("encoding", [F16, BF16, F8E4M3])
def test_scatter_is_read_back_by_vllm_and_crosses_the_wire(encoding):
    n, table = 33, [11, 4, 6]
    k, v = sequence(n, 3)
    s, fp8 = np.array([0.5, 0.25], np.float32), encoding == F8E4M3
    tk, tv = (
        encode(x.transpose(1, 0, 2), encoding, scale=s) if fp8 else encode(x.transpose(1, 0, 2), encoding)
        for x in (k, v)
    )
    layer = vllm_layer(encoding, True)
    vllm_paged.scatter(tk, tv, as_numpy(layer, encoding), table)

    key_cache, _ = layer.transpose(1, 2).split(D, dim=-1)
    blocks, offs = np.asarray(table)[np.arange(n) // BS], np.arange(n) % BS
    tview, nview = NUMPY_VIEW[encoding]
    vllm_k = key_cache.view(tview)[blocks, offs].numpy().view(nview).transpose(1, 0, 2)
    assert np.array_equal(vllm_k, tk.data["x"])

    gk, gv = vllm_paged.gather(as_numpy(layer, encoding), table, n, encoding, s, s)
    out: list[bytes] = []
    fmt = wire.TensorFormat(encoding)
    w = wire.Writer(wire.collect(out), wire.Descriptor("t", 1, H, D, D, "split_half", 1e4, n, 0, fmt, fmt))
    w.layer(0, gk, gv, 8)
    w.end()
    seq = wire.read(b"".join(out))
    assert np.array_equal(seq.k[0].decode(), tk.decode())


def test_refusals():
    layer = np.zeros((NB, H, BS, 2 * D), np.float16)
    with pytest.raises(ValueError, match="cannot hold"):
        vllm_paged.gather(layer, [0], BS + 1, F16)
    with pytest.raises(TypeError):
        vllm_paged.gather(layer, [0], 4, F8E4M3)
    with pytest.raises(ValueError, match="1 or 2"):
        vllm_paged.gather(np.zeros((NB, H, BS, 2 * D), np.uint8), [0], 4, F8E4M3, np.ones(3))
    x = np.zeros((H, 4, D), np.float32)
    with pytest.raises(ValueError):
        vllm_paged.scatter(encode(x, F16, rope.GGML_LLAMA_PERMUTED), encode(x, F16), layer, [0])
