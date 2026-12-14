import struct

import numpy as np
import pytest

from xkv import rope
from xkv.engines import ggml_state
from xkv.tensor import F16, Q8_0, encode

H, S, D, L = 3, 7, 64, 2


def _state(enc, v_trans, n_rot):
    rng = np.random.default_rng(8)
    ks = [encode(rng.standard_normal((H, S, D)), enc, rope.GGML_LLAMA_PERMUTED, n_rot) for _ in range(L)]
    vs = [encode(rng.standard_normal((H, S, D)), enc, rope.HF, n_rot) for _ in range(L)]
    return ggml_state.GgmlSeqState(0, np.arange(10, 10 + S, dtype=np.int32), v_trans, n_rot, n_rot, ks, vs)


@pytest.mark.parametrize(("enc", "v_trans", "n_rot"), [(F16, False, 0), (F16, True, 0), (Q8_0, False, 64)])
def test_emit_parse_emit_is_byte_identical(enc, v_trans, n_rot):
    st = _state(enc, v_trans, n_rot)
    blob = ggml_state.emit(st)
    back = ggml_state.parse(blob, H, D, k_dim_order=rope.GGML_LLAMA_PERMUTED)
    assert ggml_state.emit(back) == blob
    assert back.positions.tolist() == st.positions.tolist() and back.n_rot_k == n_rot
    for a, b in zip(st.k + st.v, back.k + back.v, strict=True):
        assert np.array_equal(a.decode(), b.decode())


def test_state_size_matches_llama_cpp_layout():
    blob = ggml_state.emit(_state(F16, False, 0))
    meta = 8 + 8 + S * 12 + 16
    tensors = 2 * L * (12 + S * H * D * 2)
    assert len(blob) == meta + tensors


def test_cell_ext_records_are_12_bytes_and_roundtrip():
    st = _state(F16, False, 0)
    st.cell_ext = np.arange(3 * S, dtype=np.int32).reshape(S, 3)
    blob = ggml_state.emit(st)
    assert len(blob) == len(ggml_state.emit(_state(F16, False, 0))) + 12 * S
    back = ggml_state.parse(blob, H, D, k_dim_order=rope.GGML_LLAMA_PERMUTED, has_cell_ext=True)
    assert np.array_equal(back.cell_ext, st.cell_ext) and ggml_state.emit(back) == blob


def test_truncated_or_foreign_state_is_rejected():
    blob = ggml_state.emit(_state(F16, False, 0))
    with pytest.raises(ValueError):
        ggml_state.parse(blob[:-1], H, D)
    with pytest.raises(ValueError):
        ggml_state.parse(b"\0" + blob[1:], H, D)


DN = ggml_state.DeltaNet((0, 2), hk=2, hv=6, dk=8, dv=4, kernel=4)  # r = 3 V heads per K head


def _llama_recurrent(conv: dict, delta: dict) -> bytes:
    """llama.cpp's recurrent section for one cell, built index by index: conv rows ggml [K-1, C] (time
    fastest), delta rows [Hv, Dv, Dk], and V heads in the converter's tiled order (HF head g*r+j at j*Hk+g)."""
    r, kv = DN.hv // DN.hk, 2 * DN.hk * DN.dk
    out = [struct.pack("<IiIi", 1, S, 1, 0), struct.pack("<II", 0, 4)]
    for kind, src in (("conv", conv), ("delta", delta)):
        for layer in DN.layers:
            x = src[layer]
            if kind == "conv":
                ll = np.empty((x.shape[1], x.shape[0]), np.float32)
                ll[:kv] = x[:, :kv].T
                for g in range(DN.hk):
                    for j in range(r):
                        hf, tiled = kv + (g * r + j) * DN.dv, kv + (j * DN.hk + g) * DN.dv
                        ll[tiled : tiled + DN.dv] = x[:, hf : hf + DN.dv].T
            else:
                ll = np.empty_like(x)
                for g in range(DN.hk):
                    for j in range(r):
                        ll[j * DN.hk + g] = x[g * r + j]
            out += [struct.pack("<iQ", 0, ll.nbytes), ll.astype("<f4").tobytes()]
    return b"".join(out)


def test_hybrid_state_parses_into_mlx_layout_with_v_heads_regrouped():
    rng = np.random.default_rng(3)
    conv = {layer: rng.standard_normal(DN.shapes["conv"]).astype(np.float32) for layer in DN.layers}
    delta = {layer: rng.standard_normal(DN.shapes["delta"]).astype(np.float32) for layer in DN.layers}
    blob = ggml_state.emit(_state(F16, False, 0)) + _llama_recurrent(conv, delta)
    st = ggml_state.parse(blob, H, D, k_dim_order=rope.GGML_LLAMA_PERMUTED, delta=DN)
    got = {(layer, kind): x for layer, kind, x in st.states}
    assert sorted(got) == [(0, "conv"), (0, "delta"), (2, "conv"), (2, "delta")]
    for layer in DN.layers:
        assert np.array_equal(got[layer, "conv"], conv[layer]) and np.array_equal(got[layer, "delta"], delta[layer])
    with pytest.raises(ValueError, match="trailing"):
        ggml_state.parse(blob + b"\0", H, D, k_dim_order=rope.GGML_LLAMA_PERMUTED, delta=DN)
