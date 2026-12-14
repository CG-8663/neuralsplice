import json
import socket
import threading

import numpy as np
import pytest
from conftest import require_mlx

from xkv import node, transport, wire
from xkv.engines import mlx_cache
from xkv.tensor import F32, Q8_0, encode

mx = require_mlx()
from mlx_lm.models import qwen3  # noqa: E402
from mlx_lm.models.cache import KVCache, make_prompt_cache  # noqa: E402

from xkv.engines.mlx_decode import PREFILL_STEP, MlxDecoder, greedy  # noqa: E402

CFG = {"n_layer": 2, "n_head_kv": 2, "head_dim": 32, "rope_theta": 1e4}


def _decoder() -> MlxDecoder:
    args = qwen3.ModelArgs(
        model_type="qwen3", hidden_size=64, num_hidden_layers=2, intermediate_size=128, num_attention_heads=4,
        rms_norm_eps=1e-6, vocab_size=97, num_key_value_heads=2, max_position_embeddings=4096, head_dim=32,
        tie_word_embeddings=True, rope_theta=1e4,
    )  # fmt: skip
    mx.random.seed(5)
    model = qwen3.Model(args)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    return MlxDecoder(model, "tiny-qwen3", mx.float16)


def _over_xkv(dec: MlxDecoder, prompt: list[int], encoding: str | None = None, hadamard: int = 0):
    """MLX's own prefill of prompt, re-encoded when encoding is given, sent through an
    XKV stream and received as the decode node would."""
    cache = make_prompt_cache(dec.model)
    (first,), _, _ = greedy(dec.model, cache, prompt, 1)
    ks, vs = mlx_cache.from_mlx(cache)
    if encoding:
        ks, vs = ([encode(t.decode(), encoding, hadamard=hadamard) for t in ts] for ts in (ks, vs))
    a, b = socket.socketpair()
    desc = node.descriptor(CFG, len(prompt), "tiny-qwen3", first, k=wire.format_of(ks[0]), v=wire.format_of(vs[0]))
    t = threading.Thread(target=transport.send, args=(a, desc, prompt, zip(ks, vs, strict=True), 64))
    t.start()
    seq = transport.receive(b)
    t.join()
    a.close()
    b.close()
    return seq


@pytest.mark.parametrize("n_prompt", [9, PREFILL_STEP + 37])
def test_decoding_from_received_kv_equals_mlx_local_prefill(n_prompt):
    dec = _decoder()
    prompt = [(7 * i + 3) % 97 for i in range(n_prompt)]
    local = dec.local(prompt, 8)
    remote = dec.remote(_over_xkv(dec, prompt), 8)
    assert remote["tokens"] == local["tokens"]
    assert remote["margins"][0] is None and remote["margins"][1:] == pytest.approx(local["margins"][1:])
    assert len(remote["step_ms"]) == len(local["step_ms"]) == 7
    assert remote["detail"]["load_ms"] > 0 and local["prefill_ms"] > 0


def _floats(seq, dtype):
    """The caches XKV's host decode builds: ggml's d * q in float32, un-rotated in float64, cast to dtype."""
    return mlx_cache.to_mlx(*([encode(t.decode(), F32) for t in ts] for ts in (seq.k, seq.v)), dtype)


EPS = {"float16": 2.0**-10, "bfloat16": 2.0**-7, "float32": 2.0**-23}


@pytest.mark.parametrize("hadamard", [0, 16])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_q8_0_kv_becomes_ggmls_values_in_the_cache_dtype(hadamard, dtype):
    """Unrotated blocks equal the host decode; rotated ones (llama.cpp's default) are un-rotated on the
    device in float32, so a value may land one rounding step away from the float64 host decode."""
    seq = _over_xkv(_decoder(), [(7 * i + 3) % 97 for i in range(40)], Q8_0, hadamard)
    dt = getattr(mx, dtype)
    for got, want in zip(mlx_cache.to_mlx(seq.k, seq.v, dt), _floats(seq, dt), strict=True):
        assert type(got) is KVCache and got.keys.dtype == dt
        for g, w in ((got.keys, want.keys), (got.values, want.values)):
            g, w = g.astype(mx.float32), w.astype(mx.float32)
            tol = 0.0 if not hadamard else 2 * EPS[dtype] * mx.abs(w).max().item()
            assert mx.abs(g - w).max().item() <= tol


@pytest.mark.parametrize("hadamard", [0, 16])
def test_q8_0_kv_decodes_like_a_float_cache_of_its_values(hadamard):
    dec = _decoder()
    seq = _over_xkv(dec, [(7 * i + 3) % 97 for i in range(40)], Q8_0, hadamard)
    remote = dec.remote(seq, 8)
    tokens, margins, _ = greedy(dec.model, _floats(seq, mx.float16), [seq.desc.next_token], 7)
    assert remote["tokens"] == [seq.desc.next_token, *tokens]
    assert remote["margins"][1:] == pytest.approx(margins, abs=1e-2)


def test_greedy_margin_is_top1_minus_top2():
    dec = _decoder()
    tokens, margins, ms = greedy(dec.model, make_prompt_cache(dec.model), [1, 2, 3], 4)
    cache = make_prompt_cache(dec.model)
    logits = dec.model(mx.array([[1, 2, 3]]), cache=cache)[0, -1].astype(mx.float32)
    top = sorted(logits.tolist(), reverse=True)
    assert tokens[0] == int(mx.argmax(logits).item())
    assert margins[0] == pytest.approx(top[0] - top[1], abs=1e-2)
    assert len(ms) == 4


HYBRID = {
    "model_type": "qwen3_5", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 4,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32, "rms_norm_eps": 1e-6, "vocab_size": 97,
    "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 16, "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 4, "full_attention_interval": 4, "tie_word_embeddings": True,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"],
    "rope_parameters": {"rope_type": "default", "rope_theta": 1e4, "partial_rotary_factor": 0.25,
                        "mrope_section": [1, 1, 2]},
}  # fmt: skip


def test_hybrid_state_and_kv_over_xkv_decode_like_mlxs_own_prefill(tmp_path):
    """A gated delta-net hybrid: three linear-attention layers send their conv and delta-rule state,
    the full-attention layer its KV; the receiver decodes the same tokens as MLX's own prefill."""
    from mlx_lm.models import qwen3_5

    mx.random.seed(7)
    model = qwen3_5.Model(qwen3_5.ModelArgs.from_dict({"model_type": "qwen3_5", "text_config": dict(HYBRID)}))
    mx.eval(model.parameters())
    dec = MlxDecoder(model, "tiny-hybrid", mx.float32)
    prompt = [(7 * i + 3) % 97 for i in range(50)]
    local = dec.local(prompt, 8)
    cache = make_prompt_cache(model)
    (first,), _, _ = greedy(model, cache, prompt, 1)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "text_config": HYBRID}))
    c = node.model_config(str(tmp_path / "config.json"))
    assert c["n_layer"] == 1 and c["kv_layers"] == [3] and c["delta"].layers == (0, 1, 2) and c["mrope"]
    ks, vs = mlx_cache.from_mlx([cache[3]])
    states = [
        (layer, kind, np.array(cache[layer][i][0].astype(mx.float32)))
        for layer in c["delta"].layers
        for i, kind in enumerate(("conv", "delta"))
    ]
    desc = node.descriptor(c, len(prompt), "tiny-hybrid", first, k=wire.format_of(ks[0]))
    a, b = socket.socketpair()
    t = threading.Thread(target=transport.send, args=(a, desc, prompt, zip(ks, vs, strict=True), 16, 2, states))
    t.start()
    seq = transport.receive(b)
    t.join()
    a.close()
    b.close()
    remote = dec.remote(seq, 8)
    assert remote["tokens"] == local["tokens"]
    assert remote["margins"][1:] == pytest.approx(local["margins"][1:], abs=1e-4)
