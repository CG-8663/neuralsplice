# Real two-machine XKV short-pair qualification (2026-12-14, w7P)

Pair: jw16-linux (RTX 5060 Ti 16GB, CUDA sm120 llama.cpp `fb8774a` ergo build)
prefill -> macstudio (M1 Ultra, mlx 0.32.5 + mlx-lm 0.32.2) decode.
Model: Qwen3-0.6B bf16 matched pair (matched_gguf from HF snapshot c1899de);
link: wired LAN (~2.5GbE).

## Checkpoint identity (qualified)
- content_hash (tools/weight_hash.py, sha256 over HF-name/shape/f32 bytes):
  gguf == hf == 6d04e0dd8a34af813c0c3e461f3cfce6d34e5919c40fad771356ac6227a6543c
- 311/311 tensors bit-identical, same orientation (diagnostic, jw16).
- Strict parity (tests/cross_engine/parity.py --strict, f32 KV): parity_ok=true,
  fidelity_ok=true; all three directions token-equal (24 greedy tokens).
- State ABI dense: n_layer=28, n_head_kv=8, head_dim=128, rope split_half, f16 KV.

## Live handoff, 4096-token prompt + 24 greedy tokens
- Remote (jw16 CUDA prefill -> wire -> Mac MLX import+decode): total 4.482 s
  ttft 1.618 s; split: pfast 0.422 / export 1.175 / wire 1.739 / import 0.316 / dfast 0.828 s
- Mac local MLX: total 1.216 s (prefill 960 ms)
- jw16 llama standalone: total 3.408 s (prefill 394 ms)
- Wire payload: 469.8 MB KV.
- Correctness: remote tokens == local tokens (byte-identical IDs), prompt_ids_equal,
  recurrent_ok, clocks_consistent.

## Live handoff, 16384-token prompt + 24 greedy tokens (n=2)
- Run 1: remote total 20.609 s (pfast 1.71 / export 4.97 / wire 6.41 /
  import 4.22 / dfast 3.29); Mac local total 11.502 s (prefill 9.702 s)
- Run 2: remote total 14.429 s; Mac local total 13.159 s (prefill 11.415 s)
- Wire payload: 1879.2 MB KV (4x the 4K payload, linear in tokens).
- Both runs lossless: tokens_equal, prompt_ids_equal, recurrent_ok,
  clocks_consistent.
- The gap does not close at 16K: transport alone (~16 s) exceeds the whole
  local pass. For the 0.6B class at ~2.5GbE there is no crossover anywhere
  in the 16K-64K band — the win regime requires a decode-side model whose
  local prefill is far slower than remote prefill + KV transport.

## Admission
- Proof record valid on identity/ABI/verification/measured schema.
- Refusal: "unverified pair: measured crossover does not win" — exposed 4.482 s
  is not < min(ta_s=3.408, tb_s=1.216). The mechanism honestly refuses a losing
  offload at this size; binds() pair checks all pass up to the economic term.

## Read
- Mechanism is lossless end-to-end on real hardware: exact checkpoint, full
  per-layer KV, no GDN/QSA on this dense model (none needed), 100% ID parity.
- No win at 4K/0.6B: wire+export (~2.9 s) exceeds a 0.96 s local prefill. Win
  regime needs a Mac-slow prefill (compute-bound model like Qwen4-35B-A3B)
  where CUDA prefill is fast and the KV stream is amortized.
- Env notes: jw16 dec26-venv ships mlx_lm 0.31.3 (2-tuple KVCache.state) —
  used w95-od-venv (0.32.2); jw16 /tmp is a 3G tmpfs at 100% — state files
  must go under ~. GGUF bf16 tensors parse as uint8 views; weight_hash.py
  decodes them.

## Same-host cross-engine (jw16 loopback, llama.cpp CUDA prefill -> mlx-omarchy CUDA decode, RTX 5060Ti 16GB, Qwen3-0.6B bf16)
- 16K prompt + 24 greedy: remote 10.256 s (pfast 1.875 / export 4.208 /
  wire 1.171 / import 1.154 / dfast 1.848) vs mlx-local 45.227 s
  (prefill 41.124 s) - 4.4x win, lossless (tokens_equal, prompt_ids_equal,
  recurrent_ok, clocks_consistent).
- 48K prompt + 24 greedy: remote 41.605 s (pfast 11.72 / export 14.35 /
  wire 1.37 / import 3.09 / dfast 11.07) vs mlx-local 251.13 s
  (prefill 241.07 s) - 6.0x win. mlx local prefill scales ~quadratic on
  this card (41 s @16K -> 241 s @48K).
- Caveat RESOLVED (wAX instrumented rerun, same card+prompt, logit-level
  proof): tokens_equal=false at 48K was a single greedy tie-flip at
  decode index 4 - remote top1 76325@12.1641 vs top2 14731@12.125
  (margin 0.039), local an exact 0.0 logit tie over the identical
  top-5 candidate set; all other margins healthy, resync at step 5.
  The KV transfer itself is lossless; the flip is borderline numerics.
  Raw: jw16 ~wAX-xkv/RESULT-48k.json.
- KV payload 5.5 GB @48K loopback: export dominates (14.3 s) over wire
  (1.4 s) - same-host transport is cheap; the win is the prefill gap.
- 64K (wAX, same card): the remote bridge path completes end-to-end at
  65536 tokens - fetch + export + wire + MLX import + 24-token decode in
  45.9 s remote_total, logit margins healthy throughout (min 0.336, no
  ties). The earlier NCTX=66560 "OOM" was host-side pinned-memory
  registration only: GGML_CUDA_NO_PINNED=1 serves resident at 9298 MiB.
  The remaining bound is decode-side, not the bridge: the local MLX
  reference for 64K KV needs a >4GB device BO and hits an Asahi driver
  window limit (VK_ERROR_OUT_OF_DEVICE_MEMORY), so tokens_equal at 64K
  is unmeasurable on this host until that moves (bigger Mac or the
  100GbE pair). Raw: jw16 ~wAX-xkv/RESULT-64k-remote.json.
  Qwen4-35B-A3B 4bit (~20 GB) still fits neither card.
- 64K RESOLVED (w7Z, same card): the decode-side bound was a single
  >4 GiB transient inside the 2048-token prefill chunk, not the KV
  itself — chunked prefill at LOCAL_STEP=512 keeps identical numerics
  and clears the window. Full ABBA (R,L,L,R) + logit-level parity audit:
  remote 47.5 s vs local 339.9 s mean = 7.16x, all 4 pairs
  tokens_equal, zero 0.0-logit ties. Receipt + raw result:
  `receipts/2026-12-14-w7z-64k-abba-samehost/`, harness
  `tools/xkv_abba_diffcheck.py`.
