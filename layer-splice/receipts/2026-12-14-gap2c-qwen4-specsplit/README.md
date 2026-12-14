# Qwen4-35B-A3B headline: cross-engine spec split (MLX draft -> llamacpp-Metal verify)

Kill-shot 2B / GAP-2C. Mac Studio M1 Ultra (macOS, 128GB), 2026-12-14
00:20-00:35 CST. Lane w82 (wB2 on the Studio lease token).

## Configuration

- **Verify**: `ls-worker-llamacpp` (patched llama.cpp `fb8774a79` + LS
  mailbox patch, Metal `-ngl 99`, threads 16, `n_ctx 8192`, `n_rs_seq 32`
  hybrid-state rollback) on `Qwen4-35B-A3B-UD-Q4_K_M` (35.18GB GGUF,
  `qwen4exp`, 41 blocks, 256 experts / 8 active, hybrid SSM+full attn,
  vocab 248320). SHA256 shard-1 `d37d19099f...` verified.
- **Draft**: `worker_mlx.py` on `qwen35-0.8b-4bit` (Qwen3.5 dense,
  `Qwen3_5ForConditionalGeneration`, identical BPE vocab to Qwen4 per
  official README-tokenizer.md), MLX GPU via `/tmp/q4draft-venv`
  (mlx-lm 0.32.2 + mlx 0.32.5; system mlx-lm 0.29.1 lacks `qwen3_5`).
- Harness: `ls_bench.py` `--arms g13c,specsplit`, `--n-draft 4 --draft-op`,
  4 prompts (19/19/19/18 tok), 128 decode tokens, prompts alternated
  g13c-first / specsplit-first (ABBA). Same-host SHM mailbox.

## Headline numbers (receipts/hq{0..3}.json)

| pair | g13c tok/s | specsplit tok/s | parity |
|------|-----------|-----------------|--------|
| 0 | 30.52 | 9.04 | exact (128/128, 0 diffs) |
| 1 | 30.85 | 11.57 | exact |
| 2 | 36.02 | 8.53 | exact |
| 3 | 30.88 | 5.99 | exact |
| **avg** | **32.07** | **8.78** | **8/8 arms exact** |

**Speedup = 0.274x. The >=1.5x gate FAILS on this pairing.**

## Correctness evidence (meets quarantine bar)

- Raw decoded text + per-prompt SHAs saved:
  `receipts/2026-12-14-gap2c-qwen4-specsplit/rawtext.json`
- External reference: patched-tree `llama-server` (built at lease time;
  LS patch adds mailbox APIs only) regenerated all 4 prompts at temp=0 —
  **SHA-identical text on all 4** (`d6fb1c9e`, `ef6a0d3b`, `d0e051e5`,
  `7dd2c996`). specsplit tokens == g13c tokens == server text (3-way).
- Cross-host determinism: same prompt on x86 g13c produced coherent
  decode (`receipts/2026-12-14-gap2c-qwen4-specsplit/q4x86.json`,
  5.18 tok/s under fleet contention).

## Why it loses (worker-instrumented, LS_DEBUG=1, receipts/2026-12-14-gap2c-qwen4-specsplit/dbg1.json)

Per spec round (~216ms, ~1.9 tokens committed):
- VERIFY batch of 5 on Metal: **105-120ms** — MoE batch decode does NOT
  amortize (~22ms/tok vs 31ms single). Spec needs near-free batch
  verify; Metal charges ~linear per row.
- Serial draft ingest (4 tok autoregression): ~55-68ms
- COMMIT + recurrent snapshot: ~15-45ms

## Sweep — falsification is operating-point independent

| draft | K | tok/s | accepted/offered |
|-------|---|-------|------------------|
| MLX qwen35-0.8b | 4 | 8.78 avg | ~25-50% |
| MLX qwen35-0.8b | 8 | 5.26 | 30/264 (11%) |
| in-process n-gram | 4 | 7.13 | 5/63 (8%) |

Even a zero-latency draft loses: acceptance ~8% => ~1.08 committed/round
at ~150ms verify-side floor. No draft speed rescues this pairing.

Flipped direction (llamacpp-0.8B draft -> MLX verify) is infeasible as
measured: `worker_mlx` has no FLAG_VERIFY path, and mlx-lm 0.32.2 has no
`qwen4_moe` module (Swift-Qwen4-35B-A3B-q4 checkpoint model_type) —
MLX cannot host the verify model at all.

## Harness fixes that landed en route (in tree)

- `ls_bench.py`: specsplit channel capacities (`drv2a` needs 1+n_draft
  u32; `d2w`/`w2d` need >=4*n_draft), `LS_DRAFT_DEVICE` env override
  (was hardcoded cpu), `text_config` nesting for VLM checkpoints
  (target + draft reads).
- Studio `ls-worker-llamacpp` rebuilt against patched tree
  (`HAVE_LLAMA_RS_SEQ` etc. — prior binary predated the patch).

## Verdict

**Lossless cross-engine draft->verify: PROVEN** (MLX-GPU draft ->
llamacpp-Metal verify, all arms exact, external SHA parity).
**Speedup >=1.5x vs fastest single engine: FALSIFIED** for
Qwen4-35B-A3B on M1 Ultra Metal — mechanism is batch-verify
non-amortization on Metal MoE plus ~150ms serialized round cost, not a
correctness bug. Spec-decode via this harness needs a verify engine
whose batched forward is near-flat in K (CUDA-class), or a verify model
whose mono rate is low enough that ~2 committed/200ms clears it.
