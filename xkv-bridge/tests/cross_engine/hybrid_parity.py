"""Hybrid (qwen3_5) state parity: llama.cpp -> XKV -> MLX on one model, CPU, float32.

usage: PYTHONPATH=xkv-bridge python hybrid_parity.py HF_DIR GGUF TOOL N_PROMPT N_GEN

The prompt is the last N_PROMPT tokens of a chat request to summarize this repository's README.

llama.cpp prefills a prompt and exports its sequence state: KV of the full-attention
layers, then the conv window and delta-rule state of every linear-attention layer.
XKV parses it, streams it through a socket pair, and MLX builds its caches and
decodes greedily from llama.cpp's first token. Compared with MLX's own prefill and
decode, token by token, and state by state against MLX's own caches (worst
max-abs error over max-abs value). Negative control: the same run with the V heads
of the delta-rule state left in llama.cpp's tiled order. Prints one JSON receipt.
"""

import json
import socket
import sys
import threading
from pathlib import Path

import mlx.core as mx
import numpy as np
from harness import llama
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from xkv import node, precision, transport, wire
from xkv.engines import ggml_state
from xkv.engines.mlx_decode import MlxDecoder, greedy


def over_xkv(c, st, n, first) -> wire.Sequence:
    desc = node.descriptor(c, n, "hybrid", first, k=wire.format_of(st.k[0]), v=wire.format_of(st.v[0]))
    a, b = socket.socketpair()
    t = threading.Thread(target=transport.send, args=(a, desc, [], zip(st.k, st.v, strict=True), 256, 2, st.states))
    t.start()
    seq = transport.receive(b)
    t.join()
    a.close()
    b.close()
    return seq


def first_difference(a: list[int], b: list[int]) -> int | None:
    return next((i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), None)


def state_error(seq, native, c) -> dict:
    worst = {}
    for layer in c["delta"].layers:
        for i, kind in enumerate(("conv", "delta")):
            mine = seq.states[layer][kind]
            ref = np.array(native[layer][i][0].astype(mx.float32))
            e = float(np.abs(mine - ref).max() / np.abs(ref).max())
            worst[kind] = max(worst.get(kind, 0.0), e)
    return worst


def main():
    hf_dir, gguf, tool, n_prompt, n_gen, *rest = sys.argv[1:6] + sys.argv[6:]
    n_prompt, n_gen = int(n_prompt), int(n_gen)
    strict = "--strict" in rest
    eps = float(next((r.split("=", 1)[1] for r in rest if r.startswith("--fragile-eps=")), "0.25"))
    mx.set_default_device(mx.cpu)
    c = node.model_config(str(Path(hf_dir, "config.json")))
    model, tok = load(hf_dir)
    model.set_dtype(mx.float32)
    text = Path(__file__).parents[2].joinpath("README.md").read_text()
    msg = [{"role": "user", "content": "Summarize this in three sentences.\n\n" + text}]
    prompt = list(tok.apply_chat_template(msg, add_generation_prompt=True))[-n_prompt:]
    Path("prompt.u32").write_bytes(np.asarray(prompt, "<u4").tobytes())

    native = make_prompt_cache(model)
    greedy(model, native, prompt, 1)
    mx.eval([x.state for x in native])
    local = MlxDecoder(model, "hybrid", mx.float32).local(prompt, n_gen)

    receipt = {"n_prompt": n_prompt, "n_gen": n_gen, "mlx_tokens": local["tokens"], "mlx_margins": local["margins"]}
    receipt["runs"] = {}
    pre = precision.from_gguf(gguf)
    dec = precision.from_hf_dir(hf_dir)
    receipt["weight_precision"] = {"prefill": pre, "decode": dec, "matched": precision.matches(pre, dec)}
    for ty in ("f32", "f16", "q8_0"):
        exp = llama(tool, "export", gguf, "prompt.u32", f"hybrid-{ty}.state", n_gen, ty, ty, "on")
        st = ggml_state.parse(
            Path(f"hybrid-{ty}.state").read_bytes(), c["n_head_kv"], c["head_dim"], has_cell_ext=c["mrope"],
            delta=c["delta"],
        )  # fmt: skip
        seq = over_xkv(c, st, n_prompt, exp["next"])
        dec = MlxDecoder(model, "hybrid", mx.float32).remote(seq, n_gen)
        run = {
            "llama_tokens": exp["tokens"],
            "xkv_mlx_tokens": dec["tokens"],
            "xkv_mlx_margins": dec["margins"],
            "llama_margins": exp["margins"],
            "first_difference_from_mlx": first_difference(dec["tokens"], local["tokens"]),
            "first_difference_from_llama": first_difference(dec["tokens"], exp["tokens"]),
            "state_error": state_error(seq, native, c),
            "kv_rotation": [st.n_rot_k, st.n_rot_v],
        }
        if c["delta"].hv != c["delta"].hk:  # negative control: V heads of the state in the wrong order
            for layer in c["delta"].layers:
                x = seq.states[layer]["delta"]
                x[:] = ggml_state._group_v(x, 0, c["delta"])
            run["v_heads_not_regrouped"] = MlxDecoder(model, "hybrid", mx.float32).remote(seq, n_gen)["tokens"]
        receipt["runs"][ty] = run

    receipt["fragile_mlx"] = [i for i, m in enumerate(local["margins"]) if m is not None and m < eps]
    # Strict gate: token-exact vs MLX's own run on the lossless transports.
    # q8_0 is gated on transport fidelity instead: it must track llama.cpp's
    # own continuation, whose quantized forward drifts internally.
    receipt["parity_ok"] = all(
        receipt["runs"][ty]["first_difference_from_mlx"] is None for ty in ("f32", "f16")
    )
    receipt["fidelity_ok"] = all(r["first_difference_from_llama"] is None for r in receipt["runs"].values())
    ok = receipt["parity_ok"] and receipt["fidelity_ok"]
    print(json.dumps(receipt, indent=1))
    return 0 if (ok or not strict) else 1


if __name__ == "__main__":
    sys.exit(main())
