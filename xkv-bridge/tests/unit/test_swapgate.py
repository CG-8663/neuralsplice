import socket
import threading
from dataclasses import replace

import numpy as np
import pytest

from xkv import costmodel, swapgate, transport, wire
from xkv.tensor import F16, encode

H, S, D, L = 2, 48, 64, 6
WAIT_S = 30


def _desc(**kw):
    return wire.Descriptor(
        "t", L, H, D, D, "split_half", 1e4, S, 0, wire.TensorFormat(F16), wire.TensorFormat(F16), **kw
    )


def _layers(seed=5):
    rng = np.random.default_rng(seed)
    return [
        (
            encode(rng.standard_normal((H, S, D)).astype(np.float16), F16),
            encode(rng.standard_normal((H, S, D)).astype(np.float16), F16),
        )
        for _ in range(L)
    ]


def _gate(gbps=10):
    return swapgate.SwapGate(costmodel.LINKS["10GbE"], setup_s=2e-3)


def test_request_boundary_always_allows():
    d = _gate().at_request_boundary()
    assert d.allowed and d.boundary is swapgate.Boundary.REQUEST and d.transfer_s == 0


def test_phase_boundary_allows_and_priced():
    d = _gate().at_phase_boundary(_desc())
    assert d.allowed and d.boundary is swapgate.Boundary.PHASE and d.transfer_s > 0


def test_mid_sequence_below_threshold_denies():
    gate = _gate()
    d = gate.mid_sequence(_desc(), 2, 4, drift_s_per_token=1e-6, remaining_tokens=8)
    assert not d.allowed and d.boundary is swapgate.Boundary.MID_SEQUENCE
    assert d.saving_s < d.transfer_s


def test_mid_sequence_above_threshold_allows():
    gate = _gate()
    d = gate.mid_sequence(_desc(), 2, 4, drift_s_per_token=1e-2, remaining_tokens=4000)
    assert d.allowed and d.layers == (2, 4)
    assert d.saving_s > d.transfer_s > 0


def test_mid_sequence_boundary_is_the_threshold():
    gate = _gate()
    desc = _desc()
    # drift chosen just under / just over the amortized cost
    transfer = gate.slice_transfer_s(desc, 0, 6)
    drift = transfer / 1000.0
    assert not gate.mid_sequence(desc, 0, 6, drift * 0.99, 1000).allowed
    assert gate.mid_sequence(desc, 0, 6, drift * 1.01, 1000).allowed


def test_spec_exports_compat_fields_for_mirror():
    s = swapgate.spec(_desc())
    assert sorted(s) == sorted(swapgate.COMPAT_FIELDS)
    assert s["n_head_kv"] == H and s["n_tokens"] == S and s["pos0"] == 0


def test_spec_hash_matches_compatibility():
    a, b = _desc(), _desc()
    assert swapgate.spec_hash(a) == swapgate.spec_hash(b)
    assert 0 <= swapgate.spec_hash(a) < 2**64
    other = replace(a, n_head_kv=4)
    assert not swapgate.compatible(a, other)
    assert swapgate.spec_hash(a) != swapgate.spec_hash(other)


def test_spec_hash_pinned_vectors():
    # Cross-implementation pins, both sides unit-tested (Zig mirror):
    # hash input = canonical JSON of spec(), sorted keys, default separators.
    mine = wire.Descriptor(
        "t", 8, 8, 64, 64, "split_half", 1e4, 96, 0,
        wire.TensorFormat(F16), wire.TensorFormat(F16),
    )
    assert swapgate.spec_hash(mine) == 0x715C4297E4138C6D
    yarn = wire.Descriptor(
        "t",
        8,
        8,
        128,
        128,
        "yarn",
        500000.0,
        8192,
        0,
        wire.TensorFormat(F16),
        wire.TensorFormat(F16),
    )
    assert swapgate.spec_hash(yarn) == 0xFA60E2ABF252EAEE


def test_cli_hash_and_check(tmp_path, capsys):
    a, b = _desc(), _desc()
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_bytes(a.to_json())
    pb.write_bytes(b.to_json())
    assert swapgate.main(["hash", str(pa)]) == 0
    out = capsys.readouterr().out.strip()
    assert out == f"0x{swapgate.spec_hash(a):016x}"
    assert swapgate.main(["check", str(pa), str(pb)]) == 0
    pb.write_bytes(replace(b, n_head_kv=4).to_json())
    assert swapgate.main(["check", str(pa), str(pb)]) == 1


def test_deny_without_compatible_state():
    gate = _gate()
    desc = _desc()
    for kw in (
        {"n_head_kv": 4},
        {"head_dim": 128},
        {"rope_theta": 5e5},
        {"n_tokens": S * 2},
        {"pos0": 7},
        {"rope_style": "interleaved"},
    ):
        bad = replace(desc, **kw)
        assert not swapgate.compatible(desc, bad)
        assert not gate.mid_sequence(desc, 0, 6, 1.0, 10_000, target=bad).allowed
        assert not gate.at_phase_boundary(desc, target=bad).allowed
    # encodings may differ: the wire carries the source format, target decodes
    other_fmt = replace(desc, k=wire.TensorFormat("f32"), v=wire.TensorFormat("f32"))
    assert swapgate.compatible(desc, other_fmt)


def test_slice_desc_maps_model_layers_and_excludes_states():
    d = swapgate.slice_desc(_desc(state_layers=[2], state_shapes={"conv": (D,)}), 2, 5)
    assert d.n_layer == 3 and d.kv_layers == [2, 3, 4] and not d.state_layers


def test_slice_wire_bytes_scales_with_layers():
    desc = _desc()
    one = swapgate.slice_wire_bytes(desc, 2, 3, 64)
    two = swapgate.slice_wire_bytes(desc, 2, 4, 64)
    per_layer = costmodel.layer_bytes(desc, S, 64)
    # the per-layer chunk bytes are constant; only the descriptor's kv_layers
    # JSON differs between the two slices
    d1, d2 = swapgate.slice_desc(desc, 2, 3), swapgate.slice_desc(desc, 2, 4)
    assert two - one == per_layer + len(d2.to_json()) - len(d1.to_json())


def test_mid_sequence_slice_roundtrip_is_bit_exact():
    """[UNIT+LIVE shape] a layer-KV slice over a real socket lands byte-identical."""
    desc, layers = _desc(), _layers()
    tokens = np.arange(S, dtype="<u4")
    lo, hi = 1, 5
    a, b = socket.socketpair()
    box = {}

    def recv():
        box["seq"] = transport.receive(b)

    t = threading.Thread(target=recv)
    t.start()
    sent = swapgate.send_slice(a, desc, tokens, layers, lo, hi, tokens_per_chunk=16)
    t.join(WAIT_S)
    assert sent == swapgate.slice_wire_bytes(desc, lo, hi, 16)
    swapgate.verify_slice(box["seq"], tokens, layers, lo, hi)  # raises on any byte drift


def test_verify_slice_rejects_layer_mismatch():
    desc, layers = _desc(), _layers()
    tokens = np.arange(S, dtype="<u4")
    a, b = socket.socketpair()
    box = {}
    t = threading.Thread(target=lambda: box.update(seq=transport.receive(b)))
    t.start()
    swapgate.send_slice(a, desc, tokens, layers, 0, 3)
    t.join(WAIT_S)
    with pytest.raises(ValueError):
        swapgate.verify_slice(box["seq"], tokens, layers, 1, 4)
