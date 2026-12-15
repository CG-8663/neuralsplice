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

## Mixed panel, default-on head `003301b` (`panel-*.json`)

8 prompts (`panel-prompts.json`), 2 each coding / reasoning / editing / summarization, chat
template, 128 greedy tokens. A = plain, split VERIFY opted out (the old behavior).
B = composite online K<=3 with split VERIFY. C = plain with the ring on, one leg.
Legs C1, A1 B1 B2 A2 A3 B3 B4 A4, one worker per prompt-leg.

Parity: 72/72 prompt-legs equal stock `llama-server` up to its stop, and all 9 legs of
each prompt are identical over 128 tokens. `sum-2` ends its turn after 1 token in stock,
so its legs decode past the end of turn (`drive` does not stop at EOG).

| | A plain | B composite | B/A |
|---|---|---|---|
| pooled | 101.88 tok/s | 101.00 tok/s | **0.991x** |
| pairs | | | 1.007 / 1.008 / 1.009 / 0.944 |
| summarization | 101.3 | 117.9 | 1.164x (344/368 accepted) |
| editing | 101.8 | 112.8 | 1.108x (488/592) |
| reasoning | 102.2 | 96.1 | 0.941x (196/384) |
| coding | 102.3 | 84.4 | 0.825x (68/420) |

Plain decode with the ring on (C) ran 99.57 tok/s, **0.977x** the opted-out plain arm, and
was 2-3.6% slower on every prompt: llama.cpp replays the last ubatch's GDN inputs on
each decode when `n_rs_seq > 0`.

That panel kept split VERIFY opt-in. Two changes followed.

## Panel v2: acceptance-priced gate + cheaper ring (`panel2-*.json`)

- splice-core: a no-drafter lookup round drafts only while
  (1 + mean accepted) x single-token ms >= lookup-round ms; while parked it probes every 8
  steps, doubling the interval after a losing probe (max 64).
- `llama-cuda-verify.patch`: a ubatch that replays and keeps no pending rows (single-token
  decode) skips the three per-layer pending-row copies. Microbench, one row: ring off 9.200 ms,
  on 9.342 ms (+1.5%, was +2.5%). Exactness unchanged: 36/36, 176/176, 176/176 + 12/12.

Same prompts, legs and parity rule. A = plain, no ring. B = online + gate + split VERIFY
(admitted via `LS_Q4_SPLIT_VERIFY=1`; the default-on head admits the same path without it).
C = plain with the ring.

| | A plain | B composite | B/A |
|---|---|---|---|
| pooled | 100.65 tok/s | 107.07 tok/s | **1.064x** |
| pairs | | | 1.046 / 1.056 / 1.049 / 1.104 |
| summarization | 98.5 | 119.0 | 1.208x (344/368 accepted) |
| editing | 98.6 | 119.3 | 1.210x (488/592) |
| reasoning | 102.8 | 96.5 | 0.939x (80/180) |
| coding | 102.9 | 97.8 | 0.951x (44/96) |

72/72 prompt-legs stock-identical; 0 refused ring trims. The A4 leg ran slow on four prompts
(1.30-1.51 s vs about 1.26 s in A1-A3), which flatters pair 4; pairs 1-3 alone give 1.050x,
and every pair is above 1.0 either way. C ran 0.995x A pooled, 0.985x against A1-A3.

## Decision

Split VERIFY is **on by default** (opt out `LS_NO_Q4_SPLIT_VERIFY=1`): pooled 1.064x with all
four pairs above 1.0 meets the preregistered gate. Coding and reasoning still lose about 5%:
the gate cut their drafts (coding offered 420 -> 96) but probes and the 1.5% ring cost remain.
Removing the ring cost entirely needs the plain GDN path for single tokens with a different
conv-state layout, a larger llama change.

The worker calibrates a throwaway context before creating the real one, so a mismatch keeps
the snapshot path instead of exiting. The external patch budget rises by exactly the 57-line
skip-copy hunk (9575 -> 9632). The tested llama tree reverse-applies this patch cleanly.
