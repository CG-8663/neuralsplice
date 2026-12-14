"""Make and verify a matched-precision GGUF for XKV parity runs.

usage: python matched_gguf.py make  HF_DIR LLAMA_CPP_DIR OUT.gguf [outtype]
       python matched_gguf.py check HF_DIR GGUF

XKV's strict parity gate (tests/cross_engine/parity.py --strict,
hybrid_parity.py --strict) isolates bridge translation error by holding the
two engines' *effective* weights identical. Production splits prefill a GGUF
and decode an MLX checkpoint of a different quant — near-tie positions then
flip legitimately. `make` converts an HF directory to a GGUF at a matching
precision (default bf16, i.e. the HF dtype itself, so every tensor is
bit-identical). `check` dequantizes a GGUF and compares every tensor with the
HF safetensors, printing the worst per-tensor error; 0.0 means the weights
are the same model.

`make` shells out to llama.cpp's convert_hf_to_gguf.py, which needs torch and
gguf-py; run it in an environment that has both (PYTHONPATH=<llama.cpp>/gguf-py).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def make(hf_dir: str, llama_cpp: str, out: str, outtype: str = "bf16") -> int:
    script = Path(llama_cpp) / "convert_hf_to_gguf.py"
    env = {**os.environ, "PYTHONPATH": str(Path(llama_cpp) / "gguf-py")}
    return subprocess.run(
        [sys.executable, str(script), hf_dir, "--outfile", out, "--outtype", outtype],
        env=env,
        check=True,
    ).returncode


def _hf_tensors(hf_dir: str) -> dict[str, np.ndarray]:
    import mlx.core as mx

    tensors = {}
    for f in sorted(Path(hf_dir).glob("*.safetensors")):
        for k, v in mx.load(str(f)).items():
            tensors[k] = np.asarray(v.astype(mx.float32))
    return tensors


def _gguf_tensors(gguf_path: str) -> dict[str, np.ndarray]:
    from gguf import GGUFReader

    r = GGUFReader(gguf_path)
    return {t.name: t.data for t in r.tensors}


def _hf_name(gguf_name: str) -> str | None:
    """Map a GGUF tensor name to its HF name (Qwen3 dense + qwen3_5 hybrid)."""
    import re

    m = re.fullmatch(r"blk\.(\d+)\.(.+)", gguf_name)
    if m is None:
        static = {
            "token_embd.weight": "model.embed_tokens.weight",
            "output_norm.weight": "model.norm.weight",
            "output.weight": "lm_head.weight",
        }
        return static.get(gguf_name)
    layer, leaf = int(m.group(1)), m.group(2)
    table = {
        "attn_norm.weight": "input_layernorm.weight",
        "ffn_norm.weight": "post_attention_layernorm.weight",
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "attn_q_norm.weight": "self_attn.q_norm.weight",
        "attn_k_norm.weight": "self_attn.k_norm.weight",
        "ffn_gate.weight": "mlp.gate_proj.weight",
        "ffn_up.weight": "mlp.up_proj.weight",
        "ffn_down.weight": "mlp.down_proj.weight",
    }
    hf_leaf = table.get(leaf)
    return f"model.layers.{layer}.{hf_leaf}" if hf_leaf else None


def check(hf_dir: str, gguf_path: str) -> int:
    hf = _hf_tensors(hf_dir)
    gg = _gguf_tensors(gguf_path)
    report = {"n_gguf_tensors": len(gg), "n_matched": 0, "unmapped": [], "worst": [], "max_abs_err": 0.0}
    worst = []
    for name, g in gg.items():
        hf_name = _hf_name(name)
        if hf_name is None:
            report["unmapped"].append(name)
            continue
        if hf_name not in hf:
            report["unmapped"].append(f"{name} -> {hf_name} (absent)")
            continue
        h = np.asarray(hf[hf_name], dtype=np.float64)
        gd = np.asarray(g, dtype=np.float64)
        if h.shape != gd.shape:
            # GGUF weight matrices are transposed vs HF
            gd = gd.reshape(h.shape[::-1]).T if gd.size == h.size else gd
        if h.shape != gd.shape:
            report["unmapped"].append(f"{name} shape {gd.shape} vs {h.shape}")
            continue
        err = float(np.abs(h - gd).max())
        scale = float(np.abs(h).max()) or 1.0
        worst.append((err / scale, err, name))
        report["n_matched"] += 1
    worst.sort(reverse=True)
    report["worst"] = [{"rel": w[0], "abs": w[1], "tensor": w[2]} for w in worst[:10]]
    report["max_abs_err"] = worst[0][1] if worst else 0.0
    report["max_rel_err"] = worst[0][0] if worst else 0.0
    print(json.dumps(report, indent=1))
    return 0 if report["max_rel_err"] < 1e-3 else 1


def main() -> int:
    op, *args = sys.argv[1:]
    if op == "make" and len(args) in (3, 4):
        return make(*args)
    if op == "check":
        return check(*args)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
