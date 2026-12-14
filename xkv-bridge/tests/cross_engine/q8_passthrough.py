"""Lossless Q8_0 passthrough: llama.cpp's quantized KV cache into an MLX QuantizedKVCache, and back.

usage: PYTHONPATH=xkv-bridge python q8_passthrough.py HF_DIR GGUF TOOL PROMPT_U32 WORKDIR N_GEN

The model must cache K in HF order (no LlamaModel.permute), so Q8_0 blocks
can move without reordering; Qwen2 qualifies. llama.cpp rotates quantized
caches with a Hadamard matrix unless LLAMA_ATTN_ROT_DISABLE=1, so the
passthrough export sets it, and a second, rotated export is the control.

P1 MLX dequantizes every passed block to ggml's d * q, bit for bit.
P2 MLX decodes from the passed cache; tokens are compared with llama.cpp's own q8_0 run.
P3 Q8_0 -> MLX affine -> Q8_0 re-emits the llama.cpp state byte for byte.
P4 the rotated export is refused for passthrough.
Prints one JSON receipt.
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from harness import llama, load_f32

from xkv import codecs
from xkv.engines import ggml_state, mlx_cache
from xkv.engines.mlx_decode import greedy
from xkv.tensor import Q8_0, EncodedTensor, q8_0_to_mlx_affine

NO_ROT = {"LLAMA_ATTN_ROT_DISABLE": "1"}


def blocks_match_ggml(q8: EncodedTensor, affine: EncodedTensor) -> bool:
    wq, s, b = (mx.array(affine.data[p]) for p in ("wq", "scales", "biases"))
    got = np.array(mx.dequantize(wq, s, b, group_size=32, bits=8))
    return bool(np.array_equal(got, codecs.q8_0_dequantize(q8.data["d"], q8.data["qs"])))


def back_to_q8_0(affine: EncodedTensor) -> EncodedTensor:
    d, qs, exact = codecs.mlx_affine8_to_q8_0(
        affine.data["wq"], affine.data["scales"], affine.data["biases"], 32, affine.params["scale_dtype"]
    )
    assert exact
    return EncodedTensor(Q8_0, affine.shape, affine.dim_order, 0, {"d": d, "qs": qs})


def main():
    hf_dir, gguf, tool, prompt_path, work, n_gen = sys.argv[1:7]
    n_gen, work = int(n_gen), Path(work)
    cfg = json.loads(Path(hf_dir, "config.json").read_text())
    h_kv, d = cfg["num_key_value_heads"], cfg["hidden_size"] // cfg["num_attention_heads"]

    state_path = work / "qwen-q8_0-norot.state"
    ll = llama(tool, "export", gguf, prompt_path, state_path, n_gen, "q8_0", "q8_0", "on", env=NO_ROT)
    blob = state_path.read_bytes()
    st = ggml_state.parse(blob, h_kv, d)
    ks = [q8_0_to_mlx_affine(t, "f32") for t in st.k]
    vs = [q8_0_to_mlx_affine(t, "f32") for t in st.v]

    model = load_f32(hf_dir)
    first = [ll["next"]]
    decoded, mlx_margins, _ = greedy(model, mlx_cache.to_mlx(ks, vs), first, n_gen - 1)
    bridged = first + decoded
    mismatch = next((i for i, (a, b) in enumerate(zip(bridged, ll["tokens"], strict=True)) if a != b), None)

    back = ggml_state.GgmlSeqState(
        st.seq_id, st.positions, st.v_trans, 0, 0, [back_to_q8_0(t) for t in ks], [back_to_q8_0(t) for t in vs]
    )

    rot_path = work / "qwen-q8_0-rot.state"
    llama(tool, "export", gguf, prompt_path, rot_path, 1, "q8_0", "q8_0", "on")
    rot = ggml_state.parse(rot_path.read_bytes(), h_kv, d)
    try:
        q8_0_to_mlx_affine(rot.k[0])
        control_refused = False
    except ValueError:
        control_refused = True

    receipt = {
        "prompt_tokens": len(st.positions),
        "n_rot_k_v": [st.n_rot_k, st.n_rot_v],
        "P1_blocks_value_exact": all(blocks_match_ggml(q, a) for q, a in zip(st.k + st.v, ks + vs, strict=True)),
        "llama_native_q8_0": ll["tokens"],
        "mlx_from_passed_cache": bridged,
        "P2_tokens_equal": mismatch is None,
        "P2_first_mismatch": mismatch,
        "llama_margins": ll["margins"],
        "mlx_margins_after_first": mlx_margins,
        "P3_state_bytes_identical": ggml_state.emit(back) == blob,
        "state_bytes": len(blob),
        "P4_rotated_n_rot": [rot.n_rot_k, rot.n_rot_v],
        "P4_rotated_refused": control_refused,
    }
    print(json.dumps(receipt, indent=1))


if __name__ == "__main__":
    main()
