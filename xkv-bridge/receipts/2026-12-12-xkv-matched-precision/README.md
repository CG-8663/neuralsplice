# Matched-precision calibration for XKV parity (2026-12-12)

Root-causes the parity misses the cold audit flagged (Qwen3-4B tokens 2–4, Qwen3.8-27B tokens 8/21, under mismatched GGUF ↔ MLX quants) and adds the strict parity gate.

## The decomposition: four error sources, only one is the bridge's

| Source | Effect measured here | Verdict |
|---|---|---|
| **Weight quant mismatch** (prefill GGUF ≠ decode checkpoint) | The KV/state is computed by *different effective weights*. Qwen3.5-0.8B Q4_0 vs bf16: conv state error 19.9%, delta state 35.8%; first divergent token 0 vs MLX, 2 vs llama.cpp (`hybrid-qwen35-0.8b-q4_0-mismatched.json`). Qwen3-0.6B Q4_0 vs bf16: KV rel error 72% (K) / 89% (V); all four trajectories diverge from token 7 (`parity-qwen3-0.6b-q4_0-mismatched.json`). | Dominant cause of the audited misses. Not fixable by the wire: a flip at margin 0.17 (Qwen3-0.6B token 7) or 0.016 (Qwen3.8-27B token 8, `../2026-12-09-gb10-m1-max-qwen38-27b-hybrid/`) is the two weight files disagreeing, not translation error. |
| **llama.cpp q8_0 KV internal drift** | llama.cpp's *own* q8_0-cache decode leaves its f32 trajectory at token 21 on Qwen3-0.6B — the bridge then reproduces that drifted trajectory **token-for-token** (`parity-qwen3-0.6b-bf16.json`, run q8_0: `llama_native` ≠ f32 native, `llama_to_mlx` == `llama_native`). | Not a bridge error. q8_0 is gated on transport fidelity, not equality with the float path. |
| **Hadamard un-rotation** | q8_0 KV with `n_rot` (256/64 hybrid, 128/64 dense) un-rotated on the MLX side: token-exact on the hybrid in all 3 transports, 24/24. | No measurable contribution. |
| **GDN conv/delta state translation** | Qwen3.5-0.8B matched: conv 0.45%, delta 0.90% relative worst-layer error — an order below the near-tie margins that could flip a token. | Below flip threshold at matched precision. |

## The fix: matched-precision calibration + a strict gate

`tools/matched_gguf.py` makes a GGUF whose effective weights are **bit-identical** to the decode side's HF/MLX weights (`check`: max tensor error 0.0 over all mapped tensors, bf16). With weights held equal, the only remaining error is bridge translation — so `parity.py --strict` and `hybrid_parity.py --strict` now gate on it:

- **f32 + f16 transports**: bridged decode == MLX native *and* re-imported decode == llama.cpp native, token-exact.
- **q8_0 transport**: transport fidelity — bridged decode == llama.cpp's *own* continuation (which may drift from the float path; that drift is llama.cpp's, and the gate proves the wire adds nothing to it).
- `fragile_mlx`/`fragile_llama` positions (top-2 margin < 0.25) are reported in every run so a flip at a near-tie reads as a predicted boundary case, not a silent regression.

Both strict runs pass cleanly:

- **Qwen3-0.6B dense** (bf16 ↔ bf16): `parity-qwen3-0.6b-bf16.json` — `parity_ok`, `fidelity_ok`, all directions token-exact, KV rel err ≤ 5.7%.
- **Qwen3.5-0.8B hybrid GDN** (bf16 ↔ bf16): `hybrid-qwen35-0.8b-bf16.json` — `parity_ok`, `fidelity_ok`, token-exact on all three transports including Hadamard-rotated q8_0.

Also fixed while here: `parity.py` derived head dim as `hidden_size / num_attention_heads`, which is 64 for Qwen3 (`head_dim` 128 in config) — wrong state parse for every Qwen3-family dense model. Now reads `config.head_dim` first.

## What this means for production splits

A prefill↔decode pair whose weight files differ in quant has no token-agreement or margin guarantee. Some misses here had margins 0.016–0.22 logits; other checked-in runs reached 1.9388 logits. Where token-exactness must be claimed — matrix rows, launch evidence — run the prefill GGUF at the decode checkpoint's precision (bf16 source or a `matched_gguf.py check`-verified conversion), or record the margin at every divergence.

## Commands

```sh
# m1-max (M1 Max, Linux): tool + matched GGUFs built per ../2026-12-07-smollm2-llama-mlx/
PYTHONPATH=xkv-bridge:xkv-bridge/tests/cross_engine python xkv-bridge/tests/cross_engine/parity.py \
  $HF_QWEN3_06B matched/qwen3-0.6b-bf16.gguf ./xkv_llama_tool prompt.u32 work 24 --strict
PYTHONPATH=xkv-bridge:xkv-bridge/tests/cross_engine python xkv-bridge/tests/cross_engine/hybrid_parity.py \
  $HF_QWEN35_08B matched/qwen35-0.8b-bf16.gguf ./xkv_llama_tool 1000 24 --strict
# mismatched controls: same commands with Qwen3-0.6B-Q4_0.gguf / Qwen3.5-0.8B-Q4_0.gguf
# weight-identity check:
PYTHONPATH=llama.cpp/gguf-py python xkv-bridge/tools/matched_gguf.py check $HF_DIR matched/qwen3-0.6b-bf16.gguf
```

Models: `Qwen/Qwen3-0.6B` + `Qwen/Qwen3.5-0.8B` bf16 snapshots (HF cache), `convert_hf_to_gguf.py --outtype bf16`; llama.cpp `fb8774a7` CPU build on m1-max; MLX 0.32.4 + mlx-lm 0.32.0 (`.venv`), CPU.
