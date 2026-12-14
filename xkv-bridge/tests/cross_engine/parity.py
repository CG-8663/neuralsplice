"""Cross-engine KV parity: llama.cpp <-> XKV <-> MLX on one model, CPU.

usage: PYTHONPATH=xkv-bridge python parity.py HF_DIR GGUF TOOL PROMPT_U32 WORKDIR N_GEN

For each llama.cpp KV type (f32, f16, q8_0):
  llama->MLX: llama.cpp prefills the prompt and exports the sequence state;
    XKV parses it, undoes llama.cpp's head-dim permutation (and its Hadamard
    rotation for quantized caches), builds an mlx-lm cache, and MLX decodes
    greedily from llama.cpp's first token. Compared with MLX's own
    prefill + decode, and with the same translation without the
    un-permutation (negative control).
  MLX->llama: MLX's own cache is re-encoded into the llama.cpp type, order
    and rotation, imported with llama_state_seq_set_data, and llama.cpp
    decodes greedily from MLX's first token. Compared with llama.cpp's own run.
Prints one JSON receipt.
"""

import json
import sys
from pathlib import Path

import numpy as np
from harness import llama, load_f32
from mlx_lm.models.cache import make_prompt_cache

from xkv import precision, rope
from xkv.engines import ggml_state, mlx_cache
from xkv.engines.mlx_decode import greedy
from xkv.tensor import encode


def kv_error(translated, native):
    worst_abs, worst_rel = 0.0, 0.0
    for t, n in zip(translated, native, strict=True):
        a, b = t.decode(), n.decode()
        d = float(np.max(np.abs(a - b)))
        worst_abs = max(worst_abs, d)
        worst_rel = max(worst_rel, d / float(np.max(np.abs(b))))
    return worst_abs, worst_rel


def fragile_positions(tokens: list[int], margins: list[float], eps: float) -> list[int]:
    """Positions whose top1-top2 margin is below eps: near-ties that any
    perturbation (weight quant, kernel order) can legitimately flip."""
    return [i for i, m in enumerate(margins[: len(tokens)]) if m is not None and m < eps]


def main():
    hf_dir, gguf, tool, prompt_path, work, n_gen, *rest = sys.argv[1:]
    n_gen = int(n_gen)
    strict = "--strict" in rest
    eps = float(next((r.split("=", 1)[1] for r in rest if r.startswith("--fragile-eps=")), "0.25"))
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    prompt = np.fromfile(prompt_path, dtype=np.uint32).tolist()

    model = load_f32(hf_dir)
    cfg = json.loads(Path(hf_dir, "config.json").read_text())
    h_kv = cfg["num_key_value_heads"]
    d = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    k_order = rope.GGML_LLAMA_PERMUTED if cfg["model_type"] == "llama" else rope.HF

    native_cache = make_prompt_cache(model)
    mlx_tokens, mlx_margins, _ = greedy(model, native_cache, prompt, n_gen)
    for c in native_cache:  # drop the decoded tokens: keep the prompt KV only
        c.trim(c.offset - len(prompt))
    mk, mv = mlx_cache.from_mlx(native_cache)

    receipt = {
        "prompt_tokens": len(prompt),
        "n_gen": n_gen,
        "mlx_native": mlx_tokens,
        "mlx_native_margins": mlx_margins,
        "runs": {},
    }
    pre = precision.from_gguf(gguf)
    dec = precision.from_hf_dir(hf_dir)
    receipt["weight_precision"] = {"prefill": pre, "decode": dec, "matched": precision.matches(pre, dec)}
    for ty in ("f32", "f16", "q8_0"):
        state_path = work / f"llama-{ty}.state"
        ll = llama(tool, "export", gguf, prompt_path, state_path, n_gen, ty, ty, "on")
        blob = state_path.read_bytes()
        st = ggml_state.parse(blob, h_kv, d, k_dim_order=k_order)
        run = {
            "llama_native": ll["tokens"],
            "llama_native_margins": ll["margins"],
            "state_bytes": len(blob),
            "n_rot_k": st.n_rot_k,
            "n_rot_v": st.n_rot_v,
            "emit_roundtrip_bytes_equal": ggml_state.emit(st) == blob,
        }

        first = [ll["next"]]
        bridged = first + greedy(model, mlx_cache.to_mlx(st.k, st.v), first, n_gen - 1)[0]
        run["llama_to_mlx"] = bridged
        run["llama_to_mlx_eq_mlx_native"] = bridged == mlx_tokens
        run["kv_k_max_abs_err"], run["kv_k_max_rel_err"] = kv_error(st.k, mk)
        run["kv_v_max_abs_err"], run["kv_v_max_rel_err"] = kv_error(st.v, mv)

        wrong = ggml_state.parse(blob, h_kv, d, k_dim_order=rope.HF)
        control = first + greedy(model, mlx_cache.to_mlx(wrong.k, wrong.v), first, n_gen - 1)[0]
        run["control_no_unpermute"] = control
        run["control_eq_mlx_native"] = control == mlx_tokens
        run["control_k_max_rel_err"] = kv_error(wrong.k, mk)[1]

        back = ggml_state.GgmlSeqState(
            0,
            np.arange(len(prompt), dtype=np.int32),
            False,
            st.n_rot_k,
            st.n_rot_v,
            [encode(k.decode(), ty, k_order, st.n_rot_k) for k in mk],
            [encode(v.decode(), ty, rope.HF, st.n_rot_v) for v in mv],
        )
        back_path = work / f"mlx-to-llama-{ty}.state"
        back_path.write_bytes(ggml_state.emit(back))
        imported = llama(tool, "import", gguf, back_path, mlx_tokens[0], n_gen, ty, ty, "on")
        run["mlx_to_llama"] = imported["tokens"]
        run["mlx_to_llama_eq_llama_native"] = imported["tokens"] == ll["tokens"]
        run["mlx_to_llama_eq_mlx_native"] = imported["tokens"] == mlx_tokens
        run["llama_to_mlx_eq_llama_native"] = bridged == ll["tokens"]
        run["fragile_mlx"] = fragile_positions(mlx_tokens, mlx_margins, eps)
        run["fragile_llama"] = fragile_positions(ll["tokens"], ll["margins"], eps)
        # Transport fidelity: the bridged decode must track the prefill
        # engine's OWN continuation. For q8_0 this differs from the float
        # trajectory because llama.cpp's quantized forward drifts internally
        # — the bridge reproduces that drift faithfully.
        run["transport_fidelity"] = bridged == ll["tokens"]
        receipt["runs"][ty] = run

    lossless = ("f32", "f16")
    receipt["parity_ok"] = all(
        receipt["runs"][ty]["llama_to_mlx_eq_mlx_native"]
        and receipt["runs"][ty]["mlx_to_llama_eq_llama_native"]
        for ty in lossless
    )
    receipt["fidelity_ok"] = all(r["transport_fidelity"] for r in receipt["runs"].values())
    ok = receipt["parity_ok"] and receipt["fidelity_ok"]
    if strict and not ok:
        print(json.dumps(receipt, indent=1))
        return 1
    print(json.dumps(receipt, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
