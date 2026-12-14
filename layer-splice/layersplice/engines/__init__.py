"""Engine backends for the LayerSplice GPU worker (ls_worker_gpu).

Each backend wraps one engine's stock model forward so a contiguous layer
range — or one sub-layer component per hop — runs over the frozen LSP1 SHM
mailbox with the engine's own kernels. Bit-exact greedy parity is the
contract: the engine's standalone decode and its LSP1 stage produce the same
tokens because the same weights and ops run in the same order.

A backend module exposes:

    def load(model_path, lo, hi, parts, n_ctx, **kw) -> Stage

Stage protocol (mirrors worker_mlx.py / ls_worker_llamacpp.cpp):

    stage.n_embd            int
    stage.h_dtype_name      "fp32"|"bf16"|"fp16" — hidden dtype on the wire
    stage.embed_tokens(ids: list[int]) -> hidden [1,S,D] engine-native
    stage.forward(h) -> hidden                 # non-hop: the owned span
    stage.step_component(h, layer_i) -> hidden # hop: layer lo+layer_i's part
    stage.argmax(h) -> (tok:int, logits_f16:bytes|None)
    stage.kv_export_records() -> iterable[bytes]   # K then V per owned layer
    stage.kv_import(records: iterable[(bytes, shape)]) -> int offset

`parts` is "all" | "attn" | "mlp" at post-residual handoff points:
  attn stage emits h += attn(input_norm(h)); mlp stage emits
  h += mlp(post_attn_norm(h)). Positions advance once per full layer cycle.
"""

ENGINES = {}


def register(name, factory):
    ENGINES[name] = factory


def load_backend(name):
    """Import the backend module on first use; the worker process must not
    import torch/vllm/sglang for an engine it is not. One literal import
    per backend so tools/boundaries.py can read every edge."""
    if name == "smoke":
        from . import smoke
        return smoke
    if name == "emmy":
        from . import emmy_backend
        return emmy_backend
    if name == "sglang":
        from . import sglang_backend
        return sglang_backend
    if name == "vllm":
        from . import vllm_backend
        return vllm_backend
    raise ValueError(f"unknown engine backend {name!r}")
