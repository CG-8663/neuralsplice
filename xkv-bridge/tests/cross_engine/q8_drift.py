"""Where does llama.cpp's q8_0 KV error come from: XKV's un-rotation, Q8_0 rounding, or the forward pass?

usage: PYTHONPATH=xkv-bridge:xkv-bridge/tests/cross_engine python q8_drift.py HF_DIR GGUF TOOL PROMPT_U32 WORKDIR

Every row is compared with MLX's native f32 KV for the same prompt:
  llama_f32        llama.cpp's f32 cache (the two-engine baseline);
  llama_q8_norot   llama.cpp's q8_0 cache with LLAMA_ATTN_ROT_DISABLE=1 (XKV only dequantizes);
  llama_q8_rot     llama.cpp's default q8_0 cache, Hadamard 64 (XKV un-rotates);
  sim_q8_norot     MLX's own KV through XKV's Q8_0 encode and decode;
  sim_q8_rot64     the same with XKV's Hadamard-64 rotation and un-rotation.
Per tensor kind: the worst layer's max|err|/max|ref| and rms(err)/rms(ref), and rms(err)/rms(ref)
for every layer. Prints one JSON receipt.
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from harness import llama, load_f32
from mlx_lm.models.cache import make_prompt_cache

from xkv import rope
from xkv.engines import ggml_state, mlx_cache
from xkv.tensor import Q8_0, encode


def errors(got: list[np.ndarray], ref: list[np.ndarray]) -> dict:
    by_layer = [float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b**2))) for a, b in zip(got, ref, strict=True)]
    worst_max = max(float(np.max(np.abs(a - b)) / np.max(np.abs(b))) for a, b in zip(got, ref, strict=True))
    return {"max_abs_over_max": worst_max, "rms_over_rms": max(by_layer), "rms_over_rms_by_layer": by_layer}


def main():
    hf_dir, gguf, tool, prompt_path, work = sys.argv[1:6]
    cfg = json.loads(Path(hf_dir, "config.json").read_text())
    h, d = cfg["num_key_value_heads"], cfg["hidden_size"] // cfg["num_attention_heads"]
    prompt = np.fromfile(prompt_path, dtype=np.uint32).tolist()

    model = load_f32(hf_dir)
    cache = make_prompt_cache(model)
    mx.eval(model(mx.array(prompt)[None], cache=cache))
    ref = dict(zip("KV", ([t.decode() for t in ts] for ts in mlx_cache.from_mlx(cache)), strict=True))

    out = {}
    for name, ty, env in (
        ("llama_f32", "f32", None),
        ("llama_q8_norot", "q8_0", {"LLAMA_ATTN_ROT_DISABLE": "1"}),
        ("llama_q8_rot", "q8_0", None),
    ):
        path = Path(work) / f"{name}.state"
        llama(tool, "export", gguf, prompt_path, path, 1, ty, ty, "on", env=env)
        st = ggml_state.parse(path.read_bytes(), h, d)
        path.unlink()
        got = {"K": [t.decode() for t in st.k], "V": [t.decode() for t in st.v]}
        out[name] = {"n_rot": [st.n_rot_k, st.n_rot_v], **{w: errors(got[w], ref[w]) for w in "KV"}}
    for name, rot in (("sim_q8_norot", 0), ("sim_q8_rot64", 64)):
        out[name] = {w: errors([encode(x, Q8_0, rope.HF, rot).decode() for x in ref[w]], ref[w]) for w in "KV"}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
