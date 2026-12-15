"""Planner unit tests: Viterbi DP, parity gate, plan emission."""

import array
import json
import struct

import pytest

from layersplice import planner
from layersplice.planner import Stage


def _f32(vals):
    return memoryview(array.array("f", vals).tobytes())


def _stages(n_layers=2):
    return [Stage(l, c) for l in range(n_layers) for c in ("attention", "ffn")]


def _inputs(engines, stages, lat_map, sw=5.0):
    lat = {(i, e): lat_map.get((i, e), lat_map.get(("*", e), 50.0)) for i in range(len(stages)) for e in engines}
    switch = {(a, b): sw for a in engines for b in engines if a != b}
    par = {(i, e): True for i in range(len(stages)) for e in engines}
    return lat, switch, par


def test_parity_identical():
    a = _f32([1.0, -2.0, 3.0, 0.5])
    assert planner.parity_ok(a, memoryview(bytes(a)), 3)


def test_parity_cosine_catches_flip():
    a = _f32([1.0, 2.0, 3.0, 4.0])
    b = _f32([1.0, -2.0, 3.0, -4.0])
    assert not planner.parity_ok(a, b, 3)


def test_parity_ulp():
    a = _f32([1.0, 2.0, 3.0])
    # +1 ulp on fp32
    b = _f32([struct.unpack("<f", struct.pack("<I", struct.unpack("<I", struct.pack("<f", v))[0] + 1))[0] for v in (1.0, 2.0, 3.0)])
    assert planner.parity_ok(a, b, 3)
    # +100 ulp fails
    c = _f32([struct.unpack("<f", struct.pack("<I", struct.unpack("<I", struct.pack("<f", v))[0] + 100))[0] for v in (1.0, 2.0, 3.0)])
    assert not planner.parity_ok(a, c, 3)


def test_dp_picks_faster_engine_when_switch_cheap():
    stages = _stages(4)
    engines = ["slow", "fast"]
    lat, sw, par = _inputs(engines, stages, {("*", "slow"): 100.0, ("*", "fast"): 20.0})
    r = planner.solve(stages, engines, lat, sw, par)
    assert set(r.assignment) == {"fast"}
    assert r.best_single_engine == "fast"


def test_dp_no_switch_when_switch_costs_more():
    # fast wins 20/layer but switching costs 500 -> stay on slow-mid
    stages = _stages(4)
    engines = ["mid", "fast"]
    lat, sw, par = _inputs(engines, stages, {("*", "mid"): 60.0, ("*", "fast"): 40.0}, sw=500.0)
    r = planner.solve(stages, engines, lat, sw, par)
    assert r.assignment == ["fast"] * 8  # pure fast: switching never needed
    r2 = planner.solve(stages, engines, lat, sw, par)
    assert not r2.switched or r2.total_us <= r2.best_single_us


def test_dp_mixed_assignment_pays_one_switch():
    # attention: fast; ffn: mid wins. One switch each layer boundary = 3 switches of 10.
    stages = _stages(4)  # [attn0, ffn0, attn1, ffn1, ...]
    engines = ["fast", "mid"]
    lat = {}
    for i, st in enumerate(stages):
        lat[(i, "fast")] = 10.0 if st.component == "attention" else 90.0
        lat[(i, "mid")] = 80.0 if st.component == "attention" else 30.0
    switch = {(a, b): 10.0 for a in engines for b in engines if a != b}
    par = {(i, e): True for i in range(len(stages)) for e in engines}
    r = planner.solve(stages, engines, lat, switch, par)
    for i, st in enumerate(stages):
        want = "fast" if st.component == "attention" else "mid"
        assert r.assignment[i] == want
    assert r.switched
    assert r.total_us < r.best_single_us


def test_parity_excludes_engine():
    stages = _stages(2)
    engines = ["a", "broken"]
    lat, sw, par = _inputs(engines, stages, {("*", "a"): 100.0, ("*", "broken"): 1.0})
    for i in range(len(stages)):
        par[(i, "broken")] = False
    r = planner.solve(stages, engines, lat, sw, par)
    assert "broken" not in r.assignment


def test_all_parity_fail_raises():
    stages = _stages(1)
    engines = ["x"]
    lat, sw, par = _inputs(engines, stages, {("*", "x"): 5.0})
    par[(0, "x")] = par[(1, "x")] = False
    with pytest.raises(RuntimeError, match="no feasible"):
        planner.solve(stages, engines, lat, sw, par)


def test_emit_plan_writes_channels(tmp_path):
    stages = _stages(3)
    engines = ["a", "b"]
    lat = {}
    for i, st in enumerate(stages):
        lat[(i, "a")] = 10.0 if st.component == "attention" else 90.0
        lat[(i, "b")] = 80.0 if st.component == "attention" else 20.0
    sw = {(x, y): 5.0 for x in engines for y in engines if x != y}
    par = {(i, e): True for i in range(len(stages)) for e in engines}
    r = planner.solve(stages, engines, lat, sw, par)
    out = planner.emit_plan(r, "sess1", tmp_path / "plan.json")
    doc = json.loads(out.read_text())
    assert doc["abi"] == 1 and doc["session"] == "sess1"
    s0, s1 = doc["stages"][0], doc["stages"][1]
    assert s0["engine"] == "a" and s1["engine"] == "b"
    assert s1["channel_in"] == "a-to-b-s1"


def _pack(vals, fmt):
    return memoryview(struct.pack(f"<{len(vals)}{fmt}", *vals))


def test_parity_fp16_identical():
    a = _pack([0.5, -1.25, 3.0, 0.001], "e")
    assert planner.parity_ok(a, a, 1)


def test_parity_fp16_catches_flip():
    a = _pack([0.5, -1.25, 3.0, 0.001], "e")
    b = _pack([0.5, -1.25, -3.0, 0.001], "e")
    assert not planner.parity_ok(a, b, 1)


def test_parity_catches_uniform_scale():
    """Cosine is scale-invariant: a 2x activation is direction-perfect but
    magnitude-wrong (a dropped scale or norm gain). fp32 refused it via the
    ULP gate; fp16/bf16 must refuse it on the norms."""
    f = _pack([0.5, -1.25, 3.0, 0.001], "f")
    f2 = _pack([1.0, -2.5, 6.0, 0.002], "f")
    assert not planner.parity_ok(f, f2, 3)
    h = _pack([0.5, -1.25, 3.0, 0.001], "e")
    h2 = _pack([1.0, -2.5, 6.0, 0.002], "e")
    assert not planner.parity_ok(h, h2, 1)

    def bf16(vals):
        return memoryview(
            b"".join(
                struct.pack("<H", struct.unpack("<I", struct.pack("<f", v))[0] >> 16)
                for v in vals
            )
        )

    assert not planner.parity_ok(
        bf16([0.5, -1.25, 3.0, 0.001]), bf16([1.0, -2.5, 6.0, 0.002]), 2)


def test_parity_norm_perturbation_within_tol_passes():
    """A norm drift inside the dtype's own tolerance is still parity."""
    a = _pack([0.5, -1.25, 3.0, 0.001], "e")
    b = _pack([0.5004, -1.2509, 3.0015, 0.001], "e")  # ~0.05% norm off, < 1e-3
    assert planner.parity_ok(a, b, 1)


def test_parity_bf16_identical():
    import array as _arr

    def bf16(vals):
        return memoryview(
            b"".join(
                struct.pack("<H", struct.unpack("<I", struct.pack("<f", v))[0] >> 16)
                for v in vals
            )
        )

    a = bf16([1.5, -2.0, 0.25, 7.0])
    assert planner.parity_ok(a, a, 2)


def test_parity_rejects_nan_and_inf():
    nan_f = _pack([1.0, float("nan"), 2.0], "f")
    inf_f = _pack([1.0, float("inf"), 2.0], "f")
    ref_f = _pack([1.0, 2.0, 2.0], "f")
    assert not planner.parity_ok(ref_f, nan_f, 3)
    assert not planner.parity_ok(ref_f, inf_f, 3)
    # identical NaN buffers must still fail the gate
    assert not planner.parity_ok(nan_f, nan_f, 3)
    nan_h = _pack([1.0, float("nan"), 2.0], "e")
    ref_h = _pack([1.0, 2.0, 2.0], "e")
    assert not planner.parity_ok(ref_h, nan_h, 1)
    assert not planner.parity_ok(nan_h, nan_h, 1)
    nan_bf = memoryview(
        b"".join(
            struct.pack("<H", struct.unpack("<I", struct.pack("<f", v))[0] >> 16)
            for v in [1.0, float("nan"), 2.0]
        )
    )
    ref_bf = memoryview(
        b"".join(
            struct.pack("<H", struct.unpack("<I", struct.pack("<f", v))[0] >> 16)
            for v in [1.0, 2.0, 2.0]
        )
    )
    assert not planner.parity_ok(ref_bf, nan_bf, 2)
    assert not planner.parity_ok(nan_bf, nan_bf, 2)


def test_emit_plan_stage0_names_host(tmp_path):
    stages = _stages(2)
    engines = ["a", "b"]
    lat, sw, par = _inputs(engines, stages, {("*", "b"): 1.0})
    r = planner.solve(stages, engines, lat, sw, par)
    doc = json.loads(planner.emit_plan(r, "sess2", tmp_path / "p.json").read_text())
    first = doc["stages"][0]
    assert "None" not in str(first["channel_in"])
    assert first["channel_in"].startswith("host-to-")
