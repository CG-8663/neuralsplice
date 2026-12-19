# MlxVerifyGreedy: verified token-exact speculative verify on MLX

`specfabric.adapters.MlxVerifyGreedy` is the in-process MLX verify engine behind the
`omarchy-mlx` worker (`ls_bench specsplit`). Three real bugs were found and fixed; the
verification contract is now met deterministically within an engine instance on the Asahi
Vulkan backend and unconditionally on the CPU backend.

Host: an M1 laptop on Asahi Linux (Vulkan via `asahi_icd.aarch64`); a dev venv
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
   decode. Fix: `_recheck_near_ties` — a row is "tied" only when its top-2 margin
   is under `_tie_recheck_margin = 0.15` (~2x the measured ~0.07 logit noise, so a
   decisive argmax is never overridden). A tied row is replayed serially from the
   committed boundary and emits the **replayed argmax** — the identical forward
   `step()` runs — so `step()` remains the model's true greedy token and verify
   emits exactly what serial decode emits at that conditioning. `tie_rechecks` /
   `tie_flips` counters record how often the replay disagreed with the batched
   argmax (the noise-floor flip rate).

`spec-fabric/tests/test_kv_checkpoint.py` feed-shape expectations were updated for the
serial refeeds and a `TestNearTiePolicy` class pins the margin (a ~0.5-margin row keeps
its true argmax; `step()` returns the greedy token on a real tie; a tied row emits the
replayed argmax and the flip counter moves); `tools/test_mlx_verify_probe.py` adds 9
probe unit tests (fake-engine).
Local suite: **153 passed** (`spec-fabric/tests` + `tools/test_mlx_verify_probe.py`;
the probe end-to-end case needs the Honeykrisp Vulkan ICD this host lacks).

## What "token-exact" means here — and the evidence

The contract: the composed draft+verify loop emits **the same token stream the same
engine's own serial greedy decode emits**.

| check | backend | result |
|---|---|---|
| Same-instance serial vs draft+verify, 128 tokens ×2 runs | Vulkan, prefixes 64/128/256 | **6/6 token-identical** under the margin-0.15 policy (`self-parity-v2.json`; `self-parity.json` is the same result on the superseded canonical policy) |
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
was available at run time; the `MLX_OMARCHY_FULL_LOGITS` path is shared, and
Metal's matmul determinism is expected to behave like CPU, but that is an expectation,
not a measurement.

## Matched before/after tok/s (Vulkan, 0.6B-4bit, 128-token decode)

Serial `step()` vs ngram-draft+verify on the same context, same engine instance
(`self-parity-v2.json`, margin-0.15 policy; the earlier `bench-margin1*.json` numbers
measured the superseded margin-1.0 canonical policy and a different emitted stream):

| prompt prefix | spec/serial ratio | draft acc | near-tie replays | batched-argmax flips |
|---:|---:|---:|---:|---:|
| 64 | **0.75–0.79x** | 85/111 = 77% | 8/run | 1/run |
| 128 | **0.52–0.56x** | 58/171 = 34% | 20/run | 3/run |
| 256 | **0.48–0.55x** | 45/202 = 22% | 16/run | 1/run |

Across the 6-run matrix **88 rows were near-tie replayed (~11% of emitted positions)
and 10 of them flipped vs the batched argmax (~1.3% noise-floor flip rate)** — that is
the measured divergence frequency a canonical policy would have hidden by overriding
true argmaxes. Parity held at 6/6 anyway: the replay emits the same forward `step()`
runs. The loss regime is honest: every verify window containing one tied row pays a
serial refeed of the whole window, and at 22–77% draft acceptance the savings do not
cover it — the raw batched path measured ~1.29x (65.7 vs 51.2 tok/s) *before* these
fixes, while emitting streams that diverged from serial decode.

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
