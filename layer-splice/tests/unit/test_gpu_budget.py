"""gpu_budget: VRAM-aware --n-gpu-layers budgeting for llama.cpp workers,
plus the emit_plan wiring that applies it to stage argv."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from layersplice import auto_router as ar, gpu_budget


def _prof(**kw):
    base = dict(path="/tmp/m.gguf", fmt="gguf", n_layers=40,
                n_kv=4, head_dim=128, size_bytes=10 << 30)
    base.update(kw)
    return ar.ModelProfile(**base)


def _ngl(argv):
    return argv[argv.index("--n-gpu-layers") + 1]


def test_kv_ctx_bytes_scales_with_ctx_and_precision():
    p = _prof()
    # 40 layers * 8192 ctx * 4 kv heads * 128 dim * (f16 K+V = 4 B/elem)
    assert gpu_budget.kv_ctx_bytes(p, 8192) == 40 * 8192 * 4 * 128 * 4
    q8 = gpu_budget.kv_ctx_bytes(p, 8192, "q8_0", "q8_0")
    assert q8 == pytest.approx(40 * 8192 * 4 * 128 * 2 * (34.0 / 32.0))
    # hybrid layout: only attention + sliding layers carry per-ctx KV
    hybrid = _prof(attention_layers=10, sliding_layers=5, recurrent_layers=25)
    assert gpu_budget.kv_ctx_bytes(hybrid, 8192) == 15 * 8192 * 4 * 128 * 4


def test_layers_for_budgets_weights_plus_kv():
    p = _prof()
    # 12 GiB card - 2 GiB headroom = 10 GiB; per layer = 256 MiB weights
    # + 16 MiB KV -> 37 layers fit, 38 does not.
    assert gpu_budget.layers_for(
        p, n_ctx=8192, vram_bytes=12 << 30, headroom_bytes=2 << 30) == 37


def test_layers_for_subtracts_draft_model_bytes():
    p = _prof()
    assert gpu_budget.layers_for(
        p, n_ctx=8192, vram_bytes=12 << 30, headroom_bytes=2 << 30,
        draft_bytes=1 << 30) == 33


def test_layers_for_returns_zero_when_nothing_fits():
    p = _prof()
    assert gpu_budget.layers_for(
        p, n_ctx=8192, vram_bytes=1 << 30, headroom_bytes=2 << 30) == 0


def test_layers_for_returns_none_without_vram_or_profile(monkeypatch):
    monkeypatch.setattr(gpu_budget, "probe_vram_bytes", lambda: None)
    assert gpu_budget.layers_for(_prof(), n_ctx=8192) is None
    assert gpu_budget.layers_for(_prof(size_bytes=0), n_ctx=8192,
                                 vram_bytes=12 << 30) is None
    assert gpu_budget.layers_for(_prof(n_layers=0), n_ctx=8192,
                                 vram_bytes=12 << 30) is None


def test_probe_vram_bytes_env_override(monkeypatch):
    monkeypatch.setenv("LS_GPU_VRAM_BYTES", str(24 << 30))
    assert gpu_budget.probe_vram_bytes() == 24 << 30


def test_file_size_missing_is_zero(tmp_path):
    f = tmp_path / "d.gguf"
    f.write_bytes(b"x" * 100)
    assert gpu_budget.file_size(f) == 100
    assert gpu_budget.file_size(tmp_path / "nope.gguf") == 0
    assert gpu_budget.file_size("") == 0
    assert gpu_budget.file_size(None) == 0


def test_emit_plan_budgets_monolith_ngl():
    p = _prof(n_layers=64, n_kv=8)
    r = ar.Route(mode="monolith", engine="llamacpp")
    gpu = {"vram_bytes": 12 << 30, "kv_k": "f16", "kv_v": "f16",
           "headroom": 2 << 30, "draft_bytes": 0, "n_ctx": 8192}
    plan = ar.emit_plan(p, r, "t", n_ctx=8192, gpu=gpu)
    argv = plan["stages"][0]["argv"]
    # 10 GiB usable; per layer = 160 MiB weights + 32 MiB KV -> 53 fit.
    assert _ngl(argv) == "53"
    # without the gpu dict the legacy blind offload stands
    plan = ar.emit_plan(p, ar.Route(mode="monolith", engine="llamacpp"),
                        "t", n_ctx=8192)
    assert _ngl(plan["stages"][0]["argv"]) == "99"


def test_emit_plan_budgets_specsplit_draft_against_remainder(tmp_path):
    # draft stage shares the card: its ngl is sized against what the main
    # stage reserved, not the whole card.
    target = _prof(n_layers=64, n_kv=8)
    draft = _prof(path="/tmp/d.gguf", n_layers=8, n_kv=8,
                  size_bytes=1 << 30)
    r = ar.Route(mode="specsplit", engine="llamacpp",
                 draft_engine="llamacpp", draft_model=draft.path, spec_k=4)
    import layersplice.auto_router as _ar
    orig = _ar.profile_model
    _ar.profile_model = lambda path: draft if "d.gguf" in str(path) else target
    try:
        gpu = {"vram_bytes": 12 << 30, "kv_k": "f16", "kv_v": "f16",
               "headroom": 2 << 30, "draft_bytes": 0, "n_ctx": 8192}
        plan = ar.emit_plan(target, r, "t", n_ctx=8192, gpu=gpu)
    finally:
        _ar.profile_model = orig
    main_ngl = int(_ngl(plan["stages"][0]["argv"]))
    draft_ngl = int(_ngl(plan["stages"][1]["argv"]))
    assert main_ngl == 53
    # the draft sees only gpu_left - main_bytes: far less than the card
    assert 0 <= draft_ngl < 99
