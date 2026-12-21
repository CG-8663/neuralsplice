import json
import zlib
from dataclasses import replace

import numpy as np
import pytest

from xkv import codecs, costmodel, rope, wire
from xkv.tensor import BF16, F8E4M3, F16, Q8_0, encode, q8_0_to_mlx_affine

H, S, D, L = 2, 21, 64, 3


def _desc(fmt: wire.TensorFormat) -> wire.Descriptor:
    return wire.Descriptor("test", L, H, D, D, "split_half", 1e4, S, 0, fmt, fmt, next_token=42)


def _tensors(enc, order=rope.HF, **kw):
    rng = np.random.default_rng(9)
    return [encode(rng.standard_normal((H, S, D)), enc, order, **kw) for _ in range(L)]


CASES = {
    "f16": (wire.TensorFormat(F16), lambda: _tensors(F16)),
    "bf16-permuted": (
        wire.TensorFormat(BF16, rope.GGML_LLAMA_PERMUTED),
        lambda: _tensors(BF16, rope.GGML_LLAMA_PERMUTED),
    ),
    "f8": (wire.TensorFormat(F8E4M3), lambda: _tensors(F8E4M3, scale=np.array([0.5, 2.0]))),
    "q8_0-rotated": (wire.TensorFormat(Q8_0, hadamard=64), lambda: _tensors(Q8_0, hadamard=64)),
    "mlx-affine8": (
        wire.TensorFormat("mlx_affine", group_size=32, bits=8, scale_dtype="f16"),
        lambda: [q8_0_to_mlx_affine(t, "f16") for t in _tensors(Q8_0)],
    ),
}


def _stream(name, chunk=8, shuffle=False):
    fmt, make = CASES[name]
    ks, vs = make(), make()
    frames: list[bytes] = []
    w = wire.Writer(wire.collect(frames), _desc(fmt))
    w.tokens(np.arange(S))
    if shuffle:
        jobs = [(layer, which, a) for layer in range(L) for which in (wire.K, wire.V) for a in range(0, S, chunk)]
        for i in np.random.default_rng(10).permutation(len(jobs)):
            layer, which, a = jobs[i]
            src = (ks if which == wire.K else vs)[layer]
            w.chunk(layer, which, a, wire.slice_tokens(src, a, min(a + chunk, S)))
    else:
        for layer in range(L):
            w.layer(layer, ks[layer], vs[layer], chunk)
    w.end()
    return frames, ks, vs


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("shuffle", [False, True])
def test_stream_roundtrip_is_exact_in_any_chunk_order(name, shuffle):
    frames, ks, vs = _stream(name, shuffle=shuffle)
    seq = wire.read(b"".join(frames))
    assert seq.desc.next_token == 42 and seq.tokens.tolist() == list(range(S))
    for a, b in zip(ks + vs, seq.k + seq.v, strict=True):
        assert np.array_equal(a.decode(), b.decode())


@pytest.mark.parametrize("name", list(CASES))
def test_payload_bytes_is_the_frame_size(name):
    fmt = CASES[name][0]
    frames, _, _ = _stream(name, chunk=S)
    assert all(len(f) == wire.chunk_frame_bytes(fmt, H, S, D) for f in frames[2:-1])


def test_reordered_frames_corruption_truncation_and_gaps_are_detected():
    frames, ks, _ = _stream("f16")
    with pytest.raises(ValueError, match="corrupt"):
        wire.read(b"".join(frames[:2] + frames[3:4] + frames[2:3] + frames[4:]))
    blob = bytearray(b"".join(frames))
    blob[len(blob) // 2] ^= 1
    with pytest.raises(ValueError, match="corrupt"):
        wire.read(bytes(blob))
    with pytest.raises(ValueError, match="truncated"):
        wire.read(b"".join(frames[:-1]))
    out: list[bytes] = []
    w = wire.Writer(wire.collect(out), _desc(CASES["f16"][0]))
    w.chunk(0, wire.K, 0, wire.slice_tokens(ks[0], 0, 8))
    w.chunk(0, wire.K, 16, wire.slice_tokens(ks[0], 16, S))
    w.end()
    with pytest.raises(ValueError, match="gap"):
        wire.read(b"".join(out))
    out = []
    w = wire.Writer(wire.collect(out), _desc(CASES["f16"][0]))
    w.chunk(0, wire.K, 8, ks[0])
    with pytest.raises(ValueError, match="outside"):
        _push_all(out)


def test_token_frame_must_match_n_tokens():
    out: list[bytes] = []
    w = wire.Writer(wire.collect(out), _desc(CASES["f16"][0]))
    w.tokens(np.arange(S + 1))
    w.end()
    with pytest.raises(ValueError, match="TOKENS"):
        wire.read(b"".join(out))


def test_writer_refuses_a_tensor_that_contradicts_the_descriptor():
    w = wire.Writer(wire.collect([]), _desc(CASES["f16"][0]))
    with pytest.raises(ValueError):
        w.chunk(0, wire.K, 0, _tensors(F16, rope.GGML_LLAMA_PERMUTED)[0])


def test_writer_refuses_affine_parameters_that_contradict_the_descriptor():
    g64_f32 = wire.TensorFormat("mlx_affine", group_size=64, bits=8, scale_dtype="f32")
    g32_f16 = q8_0_to_mlx_affine(_tensors(Q8_0)[0], "f16")
    assert wire.payload_bytes(g64_f32, H, S, D) == wire.payload_bytes(
        wire.TensorFormat("mlx_affine", group_size=32, bits=8, scale_dtype="f16"), H, S, D
    )
    w = wire.Writer(wire.collect([]), _desc(g64_f32))
    with pytest.raises(ValueError, match="descriptor"):
        w.chunk(0, wire.K, 0, g32_f16)


def _f8_stream(scales):
    fmt = wire.TensorFormat(F8E4M3)
    out: list[bytes] = []
    w = wire.Writer(wire.collect(out), wire.Descriptor("t", 1, H, D, D, "split_half", 1e4, 2, 0, fmt, fmt))
    for a, s in enumerate(scales):
        x = np.full((H, 1, D), 1.0 + a, np.float32)
        t = encode(x, F8E4M3, scale=np.full(H, s, np.float32))
        w.chunk(0, wire.K, a, t)
        w.chunk(0, wire.V, a, t)
    w.end()
    return b"".join(out)


def test_f8_chunks_must_share_their_tensor_scales():
    seq = wire.read(_f8_stream([0.5, 0.5]))
    assert seq.k[0].decode()[:, :, 0].tolist() == [[1.0, 2.0]] * H
    with pytest.raises(ValueError, match="scale"):
        wire.read(_f8_stream([1.0, 2.0]))


def test_q8_0_frame_is_34_bytes_per_32_values():
    assert wire.payload_bytes(wire.TensorFormat(Q8_0), H, S, D) == H * S * D // 32 * codecs.Q8_0_BLOCK_BYTES


def _push_all(frames):
    r, done = wire.Reader(), []
    for f in frames:
        hdr = f[: wire.FRAME.size]
        layer = r.push(hdr, f[wire.FRAME.size : wire.FRAME.size + r.payload_len(hdr)])
        if layer is not None:
            done.append(layer)
    return r, done


def test_reader_reports_each_layer_when_its_last_k_or_v_chunk_lands():
    frames, _, _ = _stream("f16", chunk=8)
    per_layer = 2 * -(-S // 8)
    r = wire.Reader()
    reported = []
    for i, f in enumerate(frames):
        hdr = f[: wire.FRAME.size]
        layer = r.push(hdr, f[wire.FRAME.size :])
        if layer is not None:
            reported.append((layer, i))
    assert reported == [(layer, 1 + (layer + 1) * per_layer) for layer in range(L)]
    _, done = _push_all(_stream("q8_0-rotated", shuffle=True)[0])
    assert sorted(done) == list(range(L))


def _header(seq, n):
    return wire.FRAME.pack(wire.MAGIC, wire.CHUNK_FRAME, 0, 0, seq, 0, n)


def test_reader_refuses_lengths_beyond_the_descriptor_before_reading_them():
    frames, _, _ = _stream("f16", chunk=S)
    r, _ = _push_all(frames[:2])
    limit = wire.CHUNK.size + wire.payload_bytes(CASES["f16"][0], H, S, D)
    assert r.payload_len(_header(2, limit)) == limit
    with pytest.raises(ValueError, match="corrupt"):
        r.payload_len(_header(2, limit + 1))
    with pytest.raises(ValueError, match="corrupt"):
        wire.Reader().payload_len(_header(0, 1 << 40))


def test_reader_refuses_frames_outside_the_descriptor_or_after_end():
    fmt = CASES["f16"][0]
    for layer, which in ((L, wire.K), (0, 2)):
        out: list[bytes] = []
        wire.Writer(wire.collect(out), _desc(fmt))._frame(
            wire.CHUNK_FRAME, wire.CHUNK.pack(layer, which, 0, 0, 0, S) + bytes(wire.payload_bytes(fmt, H, S, D))
        )
        with pytest.raises(ValueError, match="outside"):
            _push_all(out)
    out = []
    w = wire.Writer(wire.collect(out), _desc(fmt))
    w.end()
    w.end()
    with pytest.raises(ValueError, match="after END"):
        _push_all(out)
    out = []
    w = wire.Writer(wire.collect(out), _desc(fmt))
    w._frame(wire.DESCRIPTOR, _desc(fmt).to_json())
    with pytest.raises(ValueError, match="second"):
        _push_all(out)


def test_end_must_be_empty_and_last():
    frames, _, _ = _stream("f16")
    blob = b"".join(frames)
    end_with_payload = wire.FRAME.pack(wire.MAGIC, wire.END, 0, 0, len(frames) - 1, zlib.crc32(b"x" * 9), 9) + b"x" * 9
    with pytest.raises(ValueError, match="corrupt"):
        wire.read(b"".join(frames[:-1]) + end_with_payload)
    second_end = wire.FRAME.pack(wire.MAGIC, wire.END, 0, 0, len(frames), zlib.crc32(b""), 0)
    for tail in (second_end, b"\x00"):
        with pytest.raises(ValueError, match="after END"):
            wire.read(blob + tail)


SHAPES = {"conv": [3, 10], "delta": [2, 4, 4]}


def _hybrid(states_for=(1, 4), drop=None):
    """A hybrid stream: KV layers are model layers 0, 2, 3; layers 1 and 4 carry a recurrent state."""
    fmt, make = CASES["f16"]
    desc = wire.Descriptor(
        "test", L, H, D, D, "split_half", 1e4, S, 0, fmt, fmt, kv_layers=[0, 2, 3], state_layers=[1, 4],
        state_shapes=SHAPES,
    )  # fmt: skip
    rng = np.random.default_rng(11)
    states = {layer: {k: rng.standard_normal(s).astype(np.float32) for k, s in SHAPES.items()} for layer in states_for}
    frames: list[bytes] = []
    w = wire.Writer(wire.collect(frames), desc)
    w.tokens(np.arange(S))
    for layer, arrays in states.items():
        for kind, x in arrays.items():
            if (layer, kind) != drop:
                w.state(layer, kind, x)
    ks, vs = make(), make()
    for layer in range(L):
        w.layer(layer, ks[layer], vs[layer], 8)
    w.end()
    return frames, states, desc


def test_hybrid_states_cross_exactly_and_count_in_the_stream_bytes():
    frames, states, desc = _hybrid()
    seq = wire.read(b"".join(frames))
    assert sorted(seq.states) == [1, 4] and seq.desc.kv_layers == [0, 2, 3]
    for layer, arrays in states.items():
        for kind, x in arrays.items():
            assert np.array_equal(seq.states[layer][kind], x)
    assert costmodel.stream_bytes(desc, 8) == sum(map(len, frames))


def test_a_missing_or_foreign_recurrent_state_is_refused():
    frames, _, _ = _hybrid(drop=(4, "delta"))
    with pytest.raises(ValueError, match="every recurrent state"):
        wire.read(b"".join(frames))
    with pytest.raises(ValueError, match="not in the descriptor"):
        _hybrid(states_for=(2,))
    frames, _, _ = _hybrid()
    forged = wire.frame(wire.STATE, 1, (wire.STATE_HEAD.pack(2, 0), np.zeros(SHAPES["conv"], "<f4")))
    with pytest.raises(ValueError, match="not in the descriptor"):
        wire.read(frames[0] + b"".join(forged) + b"".join(frames[1:]))


def _mixed_desc() -> wire.Descriptor:
    """fp16 anchor layers, q8_0 middle layers (per-layer precision)."""
    f16 = wire.TensorFormat(F16)
    q8 = wire.TensorFormat(Q8_0)
    return wire.Descriptor(
        "test", L, H, D, D, "split_half", 1e4, S, 0, f16, f16, next_token=42,
        layer_formats=[wire.LayerFormats() for _ in range(L)],
    )


def test_layer_formats_roundtrip_without_uniform_upcast():
    d = _mixed_desc()
    d.layer_formats[0] = wire.LayerFormats(k=wire.TensorFormat(Q8_0))  # first layer Q8_0 too
    rng = np.random.default_rng(11)
    frames: list[bytes] = []
    w = wire.Writer(wire.collect(frames), d)
    w.tokens(np.arange(S))
    # Layer 0 overrides K to Q8_0; layers 1..2 inherit the uniform fp16.
    ks = [encode(rng.standard_normal((H, S, D)), Q8_0 if layer == 0 else F16) for layer in range(L)]
    vs = [encode(rng.standard_normal((H, S, D)), F16) for _ in range(L)]
    for layer in range(L):
        w.layer(layer, ks[layer], vs[layer], 8)
    w.end()
    seq = wire.read(b"".join(frames))
    assert seq.desc.layer_formats[0].k == wire.TensorFormat(Q8_0)
    assert seq.desc.layer_formats[1].k is None  # inherits the uniform fp16
    for layer in range(L):
        k, v = seq.k[layer], seq.v[layer]
        assert k.encoding == (Q8_0 if layer == 0 else F16)
        assert v.encoding == F16
        # No uniform upcast happened: Q8_0 layers keep their blocks, fp16 keep fp16 bytes.
        np.testing.assert_array_equal(k.decode(), ks[layer].decode())
        np.testing.assert_array_equal(v.decode(), vs[layer].decode())


def test_layer_format_overrides_have_to_match_the_chunk():
    f16 = wire.TensorFormat(F16)
    q8 = wire.TensorFormat(Q8_0)
    d = wire.Descriptor(
        "test", L, H, D, D, "split_half", 1e4, S, 0, f16, f16, next_token=42,
        layer_formats=[wire.LayerFormats(), wire.LayerFormats(k=q8),
                       wire.LayerFormats()],
    )
    rng = np.random.default_rng(12)
    frames: list[bytes] = []
    w = wire.Writer(wire.collect(frames), d)
    wrong = encode(rng.standard_normal((H, S, D)), F16)  # layer 1 K is Q8_0 on the wire
    with pytest.raises(ValueError, match="does not match the descriptor"):
        w.chunk(1, wire.K, 0, wrong)


def test_layer_formats_must_cover_n_layer():
    f16 = wire.TensorFormat(F16)
    with pytest.raises(ValueError, match="layer_formats"):
        wire.Descriptor.from_json(
            wire.Descriptor("t", L, H, D, D, "split_half", 1e4, S, 0, f16, f16,
                            layer_formats=[wire.LayerFormats()]).to_json()
        )


def test_layer_format_defaults_apply_outside_overrides():
    f16 = wire.TensorFormat(F16)
    q8 = wire.TensorFormat(Q8_0)
    d = wire.Descriptor(
        "t", 4, H, D, D, "split_half", 1e4, 8, 0, f16, f16,
        layer_formats=[wire.LayerFormats(), wire.LayerFormats(k=q8, v=q8),
                       wire.LayerFormats(), wire.LayerFormats()],
    )
    assert d.layer_format(wire.K, 1) == q8          # overridden
    assert d.layer_format(wire.V, 1) == q8          # overridden on both sides
    assert d.layer_format(wire.K, 2) == f16         # None inherits uniform
    assert d.layer_format(wire.V, 3) == f16


def test_swapgate_slices_layer_formats_with_the_layer_window():
    from xkv.swapgate import slice_desc

    f16 = wire.TensorFormat(F16)
    q8 = wire.TensorFormat(Q8_0)
    d = wire.Descriptor(
        "t", 4, H, D, D, "split_half", 1e4, S, 0, f16, f16,
        layer_formats=[wire.LayerFormats(k=q8, v=q8), wire.LayerFormats(),
                       wire.LayerFormats(k=q8), wire.LayerFormats(v=q8)],
    )
    s = slice_desc(d, 1, 3)
    assert [lf.k is None for lf in s.layer_formats] == [True, False]
    assert s.layer_formats[0].v is None   # layer 1: no overrides
    assert s.layer_formats[1].k == q8     # layer 2: k overridden, v inherited
    assert s.layer_formats[1].v is None


def test_reader_accepts_a_chunk_larger_than_the_uniform_bound():
    """A q8_0 override shrinks a chunk; the anchor f16 chunk must still be
    accepted even though the descriptor-level bound was computed for q8."""
    f16 = wire.TensorFormat(F16)
    q8 = wire.TensorFormat(Q8_0)
    d = wire.Descriptor(
        "t", 2, H, D, D, "split_half", 1e4, S, 0, q8, q8,  # uniform q8: smaller payloads
        layer_formats=[wire.LayerFormats(k=f16), wire.LayerFormats()],  # anchor upgrade: BIGGER chunk
    )
    rng = np.random.default_rng(13)
    frames: list[bytes] = []
    w = wire.Writer(wire.collect(frames), d)
    w.tokens(np.arange(S))
    w.layer(0, encode(rng.standard_normal((H, S, D)), F16), encode(rng.standard_normal((H, S, D)), Q8_0), 8)
    w.layer(1, encode(rng.standard_normal((H, S, D)), Q8_0), encode(rng.standard_normal((H, S, D)), Q8_0), 8)
    w.end()
    seq = wire.read(b"".join(frames))
    assert seq.k[0].encoding == F16


def _prefix_setup():
    """A full stream that declares and seeds a shared read-only prefix."""
    f16 = wire.TensorFormat(F16)
    q8 = wire.TensorFormat(Q8_0)
    P, T = 8, 6  # prefix tokens, private-tail tokens
    d = wire.Descriptor(
        "shared-model", L, H, D, D, "split_half", 1e4, S, 0, f16, f16, next_token=42,
        prefix_hash="abc123", tail_offset_tokens=P,
        layer_formats=[wire.LayerFormats(k=q8, v=q8), wire.LayerFormats(),
                       wire.LayerFormats()],
    )
    rng = np.random.default_rng(21)
    frames: list[bytes] = []
    cache: dict = {}
    w = wire.Writer(wire.collect(frames), d)
    w.tokens(np.arange(S))
    ks = [encode(rng.standard_normal((H, S, D)), Q8_0 if layer == 0 else F16) for layer in range(L)]
    vs = [encode(rng.standard_normal((H, S, D)), Q8_0 if layer == 0 else F16) for layer in range(L)]
    for layer in range(L):
        w.layer(layer, ks[layer], vs[layer], 8)
    w.end()
    return d, frames, cache, ks, vs, P, T


def test_prefix_only_publishes_after_a_complete_stream():
    _, frames, cache, *_ = _prefix_setup()
    with pytest.raises(ValueError, match="truncated"):
        wire.read(b"".join(frames[:-1]), cache)
    assert not cache
    wire.read(b"".join(frames), cache)
    assert len(cache) == 1


def test_mixed_layer_byte_prediction_matches_actual_frames():
    from xkv import swapgate

    d, frames, *_ = _prefix_setup()
    assert costmodel.stream_bytes(d, 8) == sum(map(len, frames))
    sd = swapgate.slice_desc(d, 0, L)
    expected = sum(map(len, frames)) + len(sd.to_json()) - len(d.to_json())
    assert swapgate.slice_wire_bytes(d, 0, L, 8) == expected


def test_empty_chunk_limit_is_invalid_even_for_an_empty_stream():
    with pytest.raises(ValueError, match="tokens_per_chunk"):
        costmodel.layer_bytes(_desc(wire.TensorFormat(F16)), 0, 0)


def test_uniform_descriptor_stays_compatible_with_original_v1():
    keys = json.loads(_desc(wire.TensorFormat(F16)).to_json())
    assert not {"layer_formats", "prefix_hash", "tail_offset_tokens"}.intersection(keys)


def test_null_layer_inherits_and_prefix_bounds_are_checked_by_descriptor_parser():
    fields = json.loads(_desc(wire.TensorFormat(F16)).to_json())
    fields["layer_formats"] = [None] * L
    desc = wire.Descriptor.from_json(json.dumps(fields).encode())
    assert desc.layer_format(wire.K, 0) == desc.k
    for invalid in (1.5, -1, S + 1, True):
        fields["tail_offset_tokens"] = invalid
        with pytest.raises(ValueError, match="tail_offset_tokens"):
            wire.Descriptor.from_json(json.dumps(fields).encode())


def test_descriptor_parser_refuses_inconsistent_dimensions():
    fields = json.loads(_desc(wire.TensorFormat(F16)).to_json())
    for name, invalid in (("n_layer", (0, -2, 1.5, "3")),
                          ("n_head_kv", (0,)),
                          ("head_dim", (0,)),
                          ("head_dim_v", (0,)),
                          ("n_tokens", (-1, 1.5)),
                          ("pos0", (-1,)),
                          ("next_token", (-2, 2**32))):
        for value in invalid:
            bad = dict(fields, **{name: value})
            with pytest.raises(ValueError, match=name):
                wire.Descriptor.from_json(json.dumps(bad).encode())
    # kv_layers, when present, names n_layer distinct model layer ids
    for kv in ([0, 1], [0, 0, 1], [0, 1, -1], "01", [0, 1, 2, 3]):
        with pytest.raises(ValueError, match="kv_layers"):
            wire.Descriptor.from_json(json.dumps(dict(fields, kv_layers=kv)).encode())
    # a model layer cannot carry both a KV tensor and a recurrent state
    with pytest.raises(ValueError, match="both KV"):
        wire.Descriptor.from_json(json.dumps(
            dict(fields, kv_layers=[0, 1, 2], state_layers=[2])).encode())
    with pytest.raises(ValueError, match="state_layers"):
        wire.Descriptor.from_json(json.dumps(
            dict(fields, state_layers=[5, 5])).encode())
    # state kinds are fixed by the ABI; shapes must be positive int lists
    for ss in ({"rope": [4]}, {"delta": []}, {"delta": [4, 0]},
               {"delta": "4"}, "delta", {"delta": [4, 1.5]}):
        with pytest.raises(ValueError, match="state_shapes"):
            wire.Descriptor.from_json(json.dumps(
                dict(fields, state_shapes=ss)).encode())
    # the consistent hybrid case parses
    desc = wire.Descriptor.from_json(json.dumps(
        dict(fields, n_layer=2, kv_layers=[0, 2], state_layers=[4],
             state_shapes={"delta": [8, 4]})).encode())
    assert desc.kv_layers == [0, 2] and desc.state_layers == [4]


def test_cached_prefix_without_a_private_tail():
    d, frames, cache, ks, vs, p, _ = _prefix_setup()
    wire.read(b"".join(frames), cache)
    out = []
    w = wire.Writer(wire.collect(out), replace(d, n_tokens=p))
    w.tokens(np.arange(p))
    w.end()
    seq = wire.read(b"".join(out), cache)
    for full, prefix in zip(ks + vs, seq.k + seq.v, strict=True):
        np.testing.assert_array_equal(prefix.decode(), full.decode()[:, :p])


def test_cached_fp8_prefix_owns_its_values_and_scales():
    fmt, make = CASES["f8"]
    d = replace(_desc(fmt), prefix_hash="fp8", tail_offset_tokens=8)
    cache = {}
    tensors = make()
    for start in (0, 8):
        out = []
        w = wire.Writer(wire.collect(out), d)
        for layer, t in enumerate(tensors):
            for which in (wire.K, wire.V):
                w.chunk(layer, which, start, wire.slice_tokens(t, start, S))
        w.end()
        seq = wire.read(b"".join(out), cache)
        for expected, got in zip(tensors, seq.k, strict=True):
            np.testing.assert_array_equal(expected.decode(), got.decode())
            got.data["x"].fill(0)
            got.data["scale"].fill(0)


@pytest.mark.parametrize("change", ["rotation", "scale", "position", "tokens", "layer_map", "missing"])
def test_prefix_hit_requires_identical_layout_and_values(change):
    fmt, make = CASES["f8"]
    d = replace(_desc(fmt), prefix_hash="prefix", tail_offset_tokens=8)
    cache = {}
    for start in (0, 8):
        out = []
        tensors = make()
        ids = np.arange(S)
        if start:
            if change == "rotation":
                d = replace(d, k=replace(fmt, hadamard=64), v=replace(fmt, hadamard=64))
                for t in tensors:
                    t.hadamard = 64
            elif change == "scale":
                tensors[0].data["scale"] *= 2
            elif change == "position":
                d = replace(d, pos0=1)
            elif change == "tokens":
                ids[0] += 1
            elif change == "layer_map":
                d = replace(d, kv_layers=[1, 3, 5])
        w = wire.Writer(wire.collect(out), d)
        w.tokens(ids)
        for layer, t in enumerate(tensors):
            if start and change == "missing" and layer == 1:
                continue
            for which in (wire.K, wire.V):
                w.chunk(layer, which, start, wire.slice_tokens(t, start, S))
        w.end()
        if not start:
            wire.read(b"".join(out), cache)
        else:
            with pytest.raises(ValueError, match="prefix|cover"):
                wire.read(b"".join(out), cache)


def test_prefix_hit_delta_handoff_splices_the_cached_prefix():
    d, frames, cache, ks, vs, P, T = _prefix_setup()
    seq = wire.read(b"".join(frames), prefix_cache=cache)
    assert len(cache) == 1
    (key, prefix), = cache.items()
    assert key == ("shared-model", "abc123")
    assert len(prefix.layers) == L
    assert all(k.shape[1] == v.shape[1] == P for k, v in prefix.layers)

    # Follow-up turn: same prefix, private tail — chunks start at the offset.
    total = P + T
    rng = np.random.default_rng(22)
    tail_frames: list[bytes] = []
    d2 = wire.Descriptor(
        "shared-model", L, H, D, D, "split_half", 1e4, total, 0, wire.TensorFormat(F16),
        wire.TensorFormat(F16), next_token=-1, prefix_hash="abc123", tail_offset_tokens=P,
        layer_formats=[wire.LayerFormats(k=wire.TensorFormat(Q8_0), v=wire.TensorFormat(Q8_0))
                       if layer == 0 else wire.LayerFormats() for layer in range(L)],
    )
    w2 = wire.Writer(wire.collect(tail_frames), d2)
    w2.tokens(np.arange(total))
    # The follow-up's per-layer formats must match the cached prefix segment's.
    tail_ks = [encode(rng.standard_normal((H, T, D)), Q8_0 if layer == 0 else F16) for layer in range(L)]
    tail_vs = [encode(rng.standard_normal((H, T, D)), Q8_0 if layer == 0 else F16) for layer in range(L)]
    for layer in range(L):
        w2.chunk(layer, wire.K, P, wire.slice_tokens(tail_ks[layer], 0, T))
        w2.chunk(layer, wire.V, P, wire.slice_tokens(tail_vs[layer], 0, T))
    w2.end()
    seq2 = wire.read(b"".join(tail_frames), prefix_cache=cache)
    for layer in range(L):
        k, v = seq2.k[layer], seq2.v[layer]
        assert k.shape == (H, total, D) and v.shape == (H, total, D)
        # Prefix segment is byte-identical to the seeded cache (no upcast, no re-transfer).
        np.testing.assert_array_equal(k.decode()[:, :P], seq.k[layer].decode()[:, :P])
        np.testing.assert_array_equal(v.decode()[:, :P], seq.v[layer].decode()[:, :P])
        # Tail segment is exactly what the follow-up bridged.
        np.testing.assert_array_equal(k.decode()[:, P:], tail_ks[layer].decode())
        np.testing.assert_array_equal(v.decode()[:, P:], tail_vs[layer].decode())


def test_prefix_miss_requires_full_transfer():
    d, frames, cache, ks, vs, P, T = _prefix_setup()
    # Fresh cache: the prefix must be transferred — a tail-only stream is refused.
    total = P + T
    d2 = wire.Descriptor(
        "shared-model", L, H, D, D, "split_half", 1e4, total, 0, wire.TensorFormat(F16),
        wire.TensorFormat(F16), next_token=-1, prefix_hash="abc123", tail_offset_tokens=P,
    )
    rng = np.random.default_rng(23)
    tail_frames: list[bytes] = []
    w2 = wire.Writer(wire.collect(tail_frames), d2)
    w2.tokens(np.arange(total))
    for layer in range(L):
        w2.chunk(layer, wire.K, P, wire.slice_tokens(encode(rng.standard_normal((H, T, D)), F16), 0, T))
        w2.chunk(layer, wire.V, P, wire.slice_tokens(encode(rng.standard_normal((H, T, D)), F16), 0, T))
    w2.end()
    with pytest.raises(ValueError, match="gap or overlap|cover"):
        wire.read(b"".join(tail_frames))


def test_prefix_hit_stream_must_start_at_the_offset():
    d, frames, cache, ks, vs, P, T = _prefix_setup()
    wire.read(b"".join(frames), prefix_cache=cache)
    total = P + T
    d2 = wire.Descriptor(
        "shared-model", L, H, D, D, "split_half", 1e4, total, 0, wire.TensorFormat(F16),
        wire.TensorFormat(F16), next_token=-1, prefix_hash="abc123", tail_offset_tokens=P,
    )
    rng = np.random.default_rng(24)
    frames2: list[bytes] = []
    w2 = wire.Writer(wire.collect(frames2), d2)
    w2.tokens(np.arange(total))
    w2.chunk(0, wire.K, P - 4, wire.slice_tokens(encode(rng.standard_normal((H, T + 4, D)), F16), 0, T + 4))
    w2.chunk(0, wire.V, P - 4, wire.slice_tokens(encode(rng.standard_normal((H, T + 4, D)), F16), 0, T + 4))
    w2.end()
    with pytest.raises(ValueError, match="must start chunks at token"):
        wire.read(b"".join(frames2), prefix_cache=cache)


@pytest.mark.parametrize("ftype", [0, 6, 99, 255])
def test_reader_refuses_unknown_frame_types(ftype):
    frames, _, _ = _stream("f16")
    smuggled = b"".join(wire.frame(ftype, 1, (b"smuggle",)))
    r = wire.Reader()
    r.push(frames[0][: wire.FRAME.size], frames[0][wire.FRAME.size :])
    with pytest.raises(ValueError, match="corrupt"):
        r.payload_len(smuggled[: wire.FRAME.size])
    with pytest.raises(ValueError, match="corrupt"):
        wire.read(frames[0] + smuggled + b"".join(frames[1:]))


def test_reader_refuses_duplicate_or_late_tokens_frames():
    fmt, make = CASES["f16"]
    ks, vs = make(), make()
    # Duplicate TOKENS back-to-back
    out: list[bytes] = []
    w = wire.Writer(wire.collect(out), _desc(fmt))
    w.tokens(np.arange(S))
    w.tokens(np.arange(S))
    with pytest.raises(ValueError, match="TOKENS"):
        _push_all(out)
    # Late TOKENS after CHUNK
    out = []
    w = wire.Writer(wire.collect(out), _desc(fmt))
    w.chunk(0, wire.K, 0, ks[0])
    w.tokens(np.arange(S))
    with pytest.raises(ValueError, match="TOKENS"):
        _push_all(out)
    # Late TOKENS after STATE
    desc = wire.Descriptor(
        "test", L, H, D, D, "split_half", 1e4, S, 0, fmt, fmt,
        kv_layers=[0, 2, 3], state_layers=[1], state_shapes={"conv": [2, 4]},
    )
    out = []
    w = wire.Writer(wire.collect(out), desc)
    w.state(1, "conv", np.zeros((2, 4), np.float32))
    w.tokens(np.arange(S))
    with pytest.raises(ValueError, match="TOKENS"):
        _push_all(out)


def test_reader_refuses_nonzero_frame_and_chunk_reserved_fields():
    frames, _, _ = _stream("f16", chunk=S)
    desc_payload = frames[0][wire.FRAME.size :]
    for flags, reserved in ((1, 0), (0xFF, 0), (0, 1), (0, 0xFFFF)):
        hdr = wire.FRAME.pack(wire.MAGIC, wire.DESCRIPTOR, flags, reserved, 0, zlib.crc32(desc_payload), len(desc_payload))
        with pytest.raises(ValueError, match="corrupt"):
            wire.Reader().payload_len(hdr)
        with pytest.raises(ValueError, match="corrupt"):
            wire.read(hdr + desc_payload + b"".join(frames[1:]))
    # Non-zero reserved fields in CHUNK header
    chunk_payload = frames[2][wire.FRAME.size :]
    layer, which, _, _, a, t = wire.CHUNK.unpack(chunk_payload[: wire.CHUNK.size])
    body = chunk_payload[wire.CHUNK.size :]
    for res0, res1 in ((1, 0), (0, 1), (0xFF, 0xFFFF)):
        bad_payload = wire.CHUNK.pack(layer, which, res0, res1, a, t) + body
        bad_hdr = wire.FRAME.pack(wire.MAGIC, wire.CHUNK_FRAME, 0, 0, 2, zlib.crc32(bad_payload), len(bad_payload))
        with pytest.raises(ValueError, match="corrupt"):
            wire.read(frames[0] + frames[1] + bad_hdr + bad_payload + b"".join(frames[3:]))


def test_descriptor_refuses_boolean_version_and_invalid_tensor_formats():
    fields = json.loads(_desc(CASES["f16"][0]).to_json())
    for bad_ver in (True, False, 1.0, "1", None):
        with pytest.raises(ValueError, match="version"):
            wire.Descriptor.from_json(json.dumps(dict(fields, version=bad_ver)).encode())
    for bad_fmt in (
        {"encoding": "unknown"},
        {"encoding": "mlx_affine", "group_size": 0, "bits": 8, "scale_dtype": "f16"},
        {"encoding": "mlx_affine", "group_size": -32, "bits": 8, "scale_dtype": "f16"},
        {"encoding": "mlx_affine", "group_size": True, "bits": 8, "scale_dtype": "f16"},
        {"encoding": "mlx_affine", "group_size": 12, "bits": 8, "scale_dtype": "f16"},
        {"encoding": "mlx_affine", "group_size": 32, "bits": 0, "scale_dtype": "f16"},
        {"encoding": "mlx_affine", "group_size": 32, "bits": 3, "scale_dtype": "f16"},
        {"encoding": "mlx_affine", "group_size": 32, "bits": 8, "scale_dtype": ""},
        {"encoding": "f16", "hadamard": 3},
        {"encoding": "f16", "hadamard": 128},
        {"encoding": "f16", "dim_order": ""},
    ):
        with pytest.raises(ValueError):
            wire.Descriptor.from_json(json.dumps(dict(fields, k=bad_fmt)).encode())
    # q8_0 requires head_dim divisible by 32
    with pytest.raises(ValueError, match="q8_0"):
        wire.Descriptor.from_json(json.dumps(dict(fields, head_dim=16, k={"encoding": "q8_0"})).encode())


@pytest.mark.parametrize("omit_tokens", [False, True])
def test_streaming_prefix_token_mismatch_rejected_before_any_layer_splices(omit_tokens):
    d, frames, cache, _, _, P, T = _prefix_setup()
    wire.read(b"".join(frames), prefix_cache=cache)
    total = P + T
    rng = np.random.default_rng(25)
    d2 = wire.Descriptor(
        "shared-model", L, H, D, D, "split_half", 1e4, total, 0, wire.TensorFormat(F16),
        wire.TensorFormat(F16), next_token=-1, prefix_hash="abc123", tail_offset_tokens=P,
        layer_formats=[wire.LayerFormats(k=wire.TensorFormat(Q8_0), v=wire.TensorFormat(Q8_0))
                       if layer == 0 else wire.LayerFormats() for layer in range(L)],
    )
    out: list[bytes] = []
    w = wire.Writer(wire.collect(out), d2)
    if not omit_tokens:
        bad_ids = np.arange(total)
        bad_ids[0] += 1
        w.tokens(bad_ids)
    for layer in range(L):
        enc = Q8_0 if layer == 0 else F16
        w.chunk(layer, wire.K, P, encode(rng.standard_normal((H, T, D)), enc))
        w.chunk(layer, wire.V, P, encode(rng.standard_normal((H, T, D)), enc))
    w.end()

    r = wire.Reader(prefix_cache=cache)
    delivered: list[int] = []
    with pytest.raises(ValueError, match="prefix token IDs"):
        for f in out:
            hdr = f[: wire.FRAME.size]
            layer = r.push(hdr, f[wire.FRAME.size : wire.FRAME.size + r.payload_len(hdr)])
            if layer is not None:
                delivered.append(layer)
    assert delivered == [] and r.layers == {}
