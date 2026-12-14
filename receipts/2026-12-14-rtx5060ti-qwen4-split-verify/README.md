# RTX 5060 Ti: Qwen4-35B-A3B split VERIFY at width 4 with ring rollback

Lane wFP, 2026-12-14. One NVIDIA GeForce RTX 5060 Ti 16 GB (CUDA sm_120, driver and
libcuda 620.73.04) on an aarch64 Linux eGPU host. Model `cos401-qwen4-35b-jwcore-r13-IQ2X-mix.gguf`
(qwen4exp, IQ2_XXS mix, sha256 `baab1b276429c3c7146dc6b130ea4312f5439fdac6ac34b5ecedbc35a9d45cd0`),
full offload 42/42 (the 11 GB `per_layer_token_embd` table stays in host memory).
llama.cpp `fb8774a7` + the lab's layer-splice changes + `llama-cuda-verify.patch` from this branch,
built for sm_120.

## Why

Before this change the worker verified one row at a time on hybrid models and rolled back
by snapshot replay. The composite (Reflex online + history lookup, K=3) accepted 88/108
drafts on this card and still ran at 1.0004x plain: fewer controller rounds, same number of
forward passes.

## Exactness (`exactness-and-cost.log`)

`test_cuda_verify` compares every one of the 248320 logits of every batched row with serial
single-row decodes, prefixes 48/90/128/255.

| build | width 4 | widths to 9 (`--ngram8`) | `--resident` (n_rs_seq=3) |
|---|---|---|---|
| split off (control) | 1/36 | | |
| patch as on main | 8/36 | 24/176 | 24/176 |
| this branch | **36/36** | **176/176** | **176/176**, rollbacks **12/12** |

The failures on main's patch: `output.weight` is Q5_K with ne00 = 2048, and MMQ-few takes
Q5_K and Q3_K from 3 columns on this arch; the guard covered only Q4_K/Q6_K at exactly 4.
The rollback check verifies 4 rows, rolls back 1-3 through the recurrent ring and compares
every logit of the next row with a serial run.

Cost of one W-row all-logit decode (48 warm rounds after a 255-token prefill), split on:
9.21 / 13.67 / 17.03 / 21.63 ms for W = 1..4 (4-row verify = 2.35x one row).

## Speed (`summary.json`, `legs.json`)

4-pair ABBA, 64 greedy tokens, copy-heavy test prompt. A = plain decode, B = composite
online K=3 with split VERIFY. Reference = unpatched stock `llama-server`.

| | plain | composite + split VERIFY |
|---|---|---|
| pooled | 101.63 tok/s | 113.53 tok/s (**1.117x**) |
| pairs | | 1.117 / 1.109 / 1.121 / 1.121 |
| tokens vs stock | 64/64 every leg | 64/64 every leg |

88/108 drafts accepted, 0 refused ring trims. B worker logs show
`calibration rows=0 rollbacks=0` and `verify_limit=4` (`B1.worker.log`); A logs
`verify_limit=1` (`A1.worker.log`).

## Scope

- This run used the opt-in build (`LS_Q4_SPLIT_VERIFY=1`). The branch head makes it the
  default (opt out with `LS_NO_Q4_SPLIT_VERIFY=1`) and moves calibration onto a throwaway
  context before the real one, so a mismatch falls back to the snapshot path instead of
  exiting. The patch comment was shortened to one line to stay inside the patch budget;
  the code is unchanged.
- One prompt, copy-heavy: a mechanism result, not a scored panel.
- One card and one model file. Other Qwen4 files and other GPUs are admitted only if the
  startup calibration passes on them.
