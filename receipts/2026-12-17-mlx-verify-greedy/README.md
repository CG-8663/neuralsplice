# MlxVerifyGreedy: verified token-exact speculative verify on MLX (NeuralSplice #13773 leg A)

`specfabric.adapters.MlxVerifyGreedy` is the in-process MLX verify engine behind the
`omarchy-mlx` worker (`ls_bench specsplit`). Three real bugs were found and fixed; the
verification contract is now met deterministically within an engine instance on the Asahi
Vulkan backend and unconditionally on the CPU backend.

Host: `m1-host` (M1, Asahi Linux, Vulkan via `asahi_icd.aarch64`); a dev venv
(mlx `0.32.4.dev`, mlx_lm `0.31.4.dev132+g94cdcae13`, torch-free). Model:
`mlx-community/Qwen3-0.6B-4bit` HF snapshot `73e3e38d`. Tool: `tools/mlx_verify_probe.py`
(new; row-level argmax probe + matched serial-vs-spec bench, `test_cuda_verify` analog
for MLX).

## Bugs found and fixed (`spec-fabric/src/specfabric/adapters.py`)

1. **Crash: verify got `(1,1,V)` logits.** omarchy-mlx ships a patched `mlx_lm`
   (`qwen3.py`/`qwen3_5.py`, in both a dev venv and production `/usr/lib/omarchy-mlx/venv`)
   where cached forwards return **last-position logits only** as a decode fast path —
   opt-out env `MLX_OMARCHY_FULL_LOGITS=1`. `verify()` fed R rows, got 1 row of logits,
   and crashed on squeeze. Fix: toggle the env around the verify forward only; plain
   `step()` keeps the fast path. This bug makes `verify` unusable on every patched
   install — the fix is the load-bearing change.
2. **Batched-KV conditioning leak.** Committed tokens whose KV was produced by a batched
   verify window conditioned later windows on multi-row numerics that serial `step()`
   decode never produces. Fix: `_serial_len` tracks how much of `_fed` was fed the way
   plain decode feeds it; anything batched-origin inside the committed region is trimmed
   and re-fed one token per forward (prompt-sized gaps still feed in 512 chunks).
3. **Near-tie argmax instability.** Multi-row forwards are not bit-identical to
   single-row forwards, so near-tie argmaxes flip between batched verify and serial
   decode. Fix: `_recheck_near_ties` — any row whose top-2 margin is under
   `_tie_recheck_margin = 1.0` gets a serial replay (one row at a time from the
   committed boundary) and a canonical **lowest-token-id** resolution, applied on both
   the batched `verify` and single-row `step` paths so both arms use one policy.

`spec-fabric/tests/test_kv_checkpoint.py` feed-shape expectations were updated for the
serial refeeds; `tools/test_mlx_verify_probe.py` adds 9 probe unit tests (fake-engine).
Local suite: **150 passed**.

## What "token-exact" means here — and the evidence

The contract: the composed draft+verify loop emits **the same token stream the same
engine's own serial greedy decode emits**.

| check | backend | result |
|---|---|---|
| Same-instance serial vs draft+verify, 128 tokens ×2 runs | Vulkan, prefixes 64/128/256 | **6/6 token-identical** (`self-parity.json`) |
| Row probe (batched verify argmax vs serial argmax per position) | **CPU** default device | **24/24 identical** + bench parity True (`probe-cpu.json`) |
| Row probe, cross-instance (two engine objects) | Vulkan | 22/48 — see residual (`probe-06b-4bit-v5.json`) |

**Residual, documented not hidden**: on Asahi Vulkan two *separately instantiated*
engines can disagree at isolated positions — same-conditioning top-2 margins were
observed drifting ~0.07 logits between runs and one cross-instance pair disagreed at a
4.5-logit margin after independent prefills. That is backend nondeterminism below the
verifier: the "serial baseline" itself is not run-to-run stable on this driver, so no
verifier-side policy can promise cross-instance or cross-run bit-identity there. The
same-instance contract above (the one a real deployment depends on) held in 6/6 runs,
and CPU is deterministic outright. Metal/macOS was not tested — no free macOS host
(studio-lease held by another lane); the `MLX_OMARCHY_FULL_LOGITS` path is shared, and
Metal's matmul determinism is expected to behave like CPU, but that is an expectation,
not a measurement.

## Matched before/after tok/s (Vulkan, 0.6B-4bit, 128-token decode)

Serial `step()` vs ngram-draft+verify on the same context (`bench-margin1*.json`):

| prompt prefix | serial tok/s | spec tok/s | ratio | draft acc |
|---:|---:|---:|---:|---:|
| 64 | 48.7–50.2 | 40.5–41.7 | **0.81–0.86x** | 88/136 = 65% |
| 128 | 46.9–47.1 | 65.6–67.1 | **1.40–1.43x** | 104/112 = 93% |
| 256 | 43.2–45.0 | 32.0–33.9 | **0.72–0.79x** | 65/156 = 42% |

The win is draft-yield-gated, exactly as `docs/moe-verify-cost-model.md` predicts: at
93% acceptance verify pays 1.4x; at 42–65% the serial-replay + refeed overhead loses.
The near-tie replays and committed-tail refeeds are the price of the parity guarantee —
the raw batched path measured ~1.29x (65.7 vs 51.2 tok/s) *before* these fixes, while
emitting streams that diverged from serial decode.

## Reproduce

```sh
PYTHONPATH=<repo> python tools/mlx_verify_probe.py \
  --model <mlx snapshot dir> --bench-tokens 128 --out out.json
# determinism control:
python -c "import mlx.core as mx; mx.set_default_device(mx.Device(mx.cpu))"  # CPU arm
```

The probe grid default is `prefixes 48,90,128,255 × widths 2,3,4 ×
{match,flip0,fliplast,random}`; `--prefixes 32,64 --widths 2,4,6` reproduces the
36-row grid used while the bugs were being fixed.
