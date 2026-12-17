# RTX 5060 Ti: Qwen4-35B-A3B split VERIFY at width 4 with ring rollback

Lane agent, 2026-12-14. One NVIDIA GeForce RTX 5060 Ti 16 GB (CUDA sm_120, driver and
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

An independent audit of that default-on head found 5 of 8 prompts below plain, and `sum-2`
decoded 128 tokens past stock's end of turn. The head went back to opt-in.

## Panel v3: every prompt above plain (`panel3-*.json`, full token ids)

Changes, each with exactness rerun (36/36, 176/176, 176/176 rows + 16/16 rollbacks, now
including a full accept):

- `llama-cuda-verify.patch`: a ubatch with nothing to replay or keep (single-token decode)
  builds the stock delta-net op. Before, fusion sent it to the generic replay kernel (79
  registers) instead of stock's MMA `gdn_single` (254 registers; `cuda-xray analyze`, sm_120a).
  One row: ring off 9.205 ms, on 9.275 ms (+0.8%).
- `llama-cuda-verify.patch`: single-token decode gets its own graph arena. With one arena for
  every batch with outputs, each draft round rebuilt the decode graph and lost its CUDA graph:
  a 4,1 shape cycle cost 37.4 ms against 30.7 ms steady; now 33.9 ms.
- splice-core: without a drafter, lookup needs the last 5 tokens to recur (was 3), and the
  coherence clamp no longer parks lookup-only drafting. `gate_sim.py` replays exact streams
  through this controller (round counts matched hardware 3/3, 3/5, 6/6, 9/9, 20/20, 30/30,
  30/30 on panel v2); it showed 3-token matches were mostly coincidences in code and prose, and
  that the clamp blocked lookup on repeated text, where it pays. **The match length was chosen
  on these same 8 prompts.**
- `drive --stop-on-eog`: legs stop where stock stops. Stock's `sum-2` reply is only the
  end-of-turn token, so `sum-2` decodes nothing in every arm.

| | A plain | B composite | B/A |
|---|---|---|---|
| pooled | 101.77 tok/s | 117.51 tok/s | **1.155x** |
| pairs | | | 1.154 / 1.157 / 1.154 / 1.153 |
| summarization | 101.0 | 139.7 | 1.383x |
| editing | 101.9 | 115.4 | 1.132x |
| reasoning | 101.9 | 114.3 | 1.122x |
| coding | 101.9 | 113.7 | 1.116x |

Per prompt (4 legs each): code-1 1.025x, code-2 1.225x, reason-1 1.153x, reason-2 1.093x,
edit-1 1.079x, edit-2 1.191x, sum-1 1.383x; sum-2 0 tokens. 72/72 prompt-legs equal stock
`llama-server`, stopping where it stops; 0 refused ring trims. Plain decode with the ring (C)
ran 0.980x plain: the ring still costs ~2% per token in the worker, more than the 0.8%
microbench.

## Held-out panel: default-on head `289a4db` (`heldout-*.json`, full token ids)

8 new prompts (`heldout-prompts.json`), 2 per domain, written before the run and never used
for tuning. Same code, arms and legs as panel v3; A opts out with `LS_NO_Q4_SPLIT_VERIFY=1`.
Exactness on that build: 36/36, 176/176, 176/176 rows + 16/16 rollbacks.

| | A plain | B composite | B/A |
|---|---|---|---|
| pooled | 101.19 tok/s | 106.78 tok/s | 1.055x |
| pairs | | | 1.071 / 1.068 / 1.042 / 1.041 |
| summarization | 100.6 | 120.2 | 1.195x |
| editing | 98.6 | 107.8 | 1.093x |
| coding | 102.8 | 101.7 | **0.989x** |
| reasoning | 101.8 | 100.1 | **0.983x** |

Per prompt: hcode-1 0.951x, hcode-2 1.030x, hreason-1 1.022x, hreason-2 0.947x, hedit-1
0.988x, hedit-2 1.212x, hsum-1 1.085x, hsum-2 1.330x. 72/72 prompt-legs equal stock; 0 refused
ring trims; C 0.981x. `gate_sim.py` on these streams flags the same losing prompts, about 2%
optimistic; no lookup match length makes every held-out prompt win.

## Ring tax on plain decode (`ring-tax-microbench.log`, `v7-*.json`)

With the ring on, a worker leg that never drafts ran ~2% slower than the opt-out (C/A 0.981 on the
held-out panel). Its two parts:

- **Per draft round, about 1.3-1.5 ms:** the decode after a VERIFY replays the kept rows. This is
  inherent to a one-state ring. Same-session microbench: 4,1 cycle 33.9 ms at ring 0 vs 35.2 ms at
  ring 3.
- **Per plain token after a round, about 0.1 ms:** the single-token graph built for that replay is
  reused for the following plain tokens. Replaying zero rows is exact, but it uses the generic replay
  kernel instead of the stock MMA one.

Head `91756a6` (v7) gave plain and replay decode separate graphs (a 4th arena) and read the conv
window in place when nothing replays. Plain tokens got cheaper: C/A 0.993, width-1 ring cost
9.19 -> 9.23 ms instead of 9.29. Two costs came with it:
- **Graph rebuilds:** llama.cpp keeps one live graph per scheduler, so every switch rebuilds.
- **Conv view on VERIFY:** the in-place window slows multi-row VERIFY by about 1.5 ms.

Net per round: +2.9 to +5.6 ms. The dev panel fell from 1.155x to 1.134x (pairs 1.133-1.135,
every prompt >= 1.033x, C/A 0.993, 72/72 stock). The held-out panel stayed where it was. Clean
pairs were 1.052-1.057, and pair 4 (1.330) is an opt-out leg stall. By median over legs:
hcode-1 0.951x, hreason-2 0.966x, hedit-1 0.979x, others 1.024-1.320x; 72/72 stock.

This patch (v9) keeps one single-token graph again (v6 speed: same-session A/B within 0.3 ms on
every cycle). It adds an explicit rule: every recurrent `can_reuse` reads one replay-pending flag
(`get_rs_any_rep`). A replay graph may run a ubatch with nothing pending; a plain graph never runs
a replaying one. v6 got this right only by invariant (single tokens never leave pending rows), and
the v7 conv-view experiment broke that (`--resident` FAIL until the hybrid checks existed). Exactness
on v9: 36/36, 176/176, 176/176 rows + 16/16 rollbacks. The remaining ~1% plain-token cost is cheaper
than a 1.6 ms rebuild per round at these panels' 5-10 plain tokens per round. The losing held-out
prompts lose on rejected rounds, not on this cost.

## Decision

Split VERIFY is **opt-in** (`LS_Q4_SPLIT_VERIFY=1`). The held-out panel fails the preregistered
gate (coding and reasoning below plain, three prompts below plain), so panel v3's every-prompt
result was partly fit to its prompts. What generalizes: summarization and editing gain
1.09-1.38x, pooled stays above plain on both panels (1.155x tuned, 1.055x held-out), and every
leg is token-identical to stock. Default-on needs the losers fixed, likely by pricing rejected
4-row rounds per prompt earlier. Removing the remaining ring cost on non-drafting decode does not
pay at these round rates (see Ring tax).

The worker calibrates a throwaway context before creating the real one, so a mismatch keeps
the snapshot path instead of exiting. The external patch budget rises by exactly the llama hunks
(72 + 54 lines, 9575 -> 9701, then +106 for the replay-pending flag, 9807). The patch is the exact
diff from the base tree to the tested tree. It reverse-applies on the tested tree and applies to the
base.
