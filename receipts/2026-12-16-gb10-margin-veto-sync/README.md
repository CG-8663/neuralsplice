# Tier-2 margin veto after the calibration fixes, GB10 ABBA: Qwen3-32B target, Qwen3-1.7B draft

Result on #100's four held-out prompts, four repeats each, every run token-identical to plain decode (48 of 48):

| Code | plain tok/s | static K=3 | behind the learned veto | veto over static | rounds vetoed |
|---|---:|---:|---:|---:|---:|
| #100 (main before this change) | 10.19 | 18.70 | 14.20 | 0.76 | 504 of 832 (61 %) |
| drafter kept in sync only (`out32-sync`) | 10.49 | 20.24 | 19.08 | 0.94 | 84 of 536 (16 %) |
| **this change (`out32`)** | 10.35 | 19.74 | **20.04** | **1.015** | **0 of 476** |

With the fixes the gate no longer vetoes rounds that pay, and the veto arm runs the same rounds as static
speculation: 1428 proposals offered, 1056 accepted, 476 rounds, 100 near-tie guards in both arms. Its 1.015x is the
host's spread on identical work (per repeat 0.959, 0.997, 1.106, 1.002), so the claim is that the learned veto now
**matches** static K=3 here; it does not beat it. On this pair speculation wins 74 % of proposals and the
calibration holds no losing pattern that also loses on prompts it did not see, so the correct gate vetoes nothing.

## What was wrong (three faults, all in the code; `layer-splice/layersplice/ls_bench.py`, `tools/train_margin_veto.py`)

1. **A plain step left a hole in the drafter's context.** A vetoed or probe step fed its token to the target only.
   Unless a prefetch was pending, the draft model never saw that token for the rest of the request. Replaying #100's
   committed ev-code stream on the host through the real Qwen3-1.7B draft worker with a gate that vetoes every other
   round (`sync_replay.py`, `harness.py`): see the table below.
2. **The gate decided on its own vetoes.** After a vetoed step the features are the gate's own output (veto_run up,
   margins frozen). #100's gate weighted veto_run at +5.89; 492 of its 504 panel vetoes were decided right after a
   veto, and the twelve veto-arm runs that entered a veto all stayed in it to the end of the request. Fault 1 fixed
   alone (`out32-sync`) still cascaded: four 19-step veto runs to the end of ev-code, 0.94x static. The gate is now
   consulted only after a speculative round.
3. **The threshold was chosen in-sample and always kept.** The sweep took the best threshold on the rounds the model
   was fitted on and never considered vetoing nothing. The trainer now scores each calibration prompt with a model
   fitted on the other three, sweeps the threshold on those scores, and ships no threshold that does not save
   time. On #100's own calibration rounds that gate never vetoes; on this run's it vetoes 4.7 % of calibration
   rounds out of fold, and none of the panel's (the highest panel score was 0.064 against a threshold of 0.168).

## Setup

As #100 (`../2026-12-16-gb10-margin-veto`), with only the code under test changed: same prompts and tokenization
(`prompts.json`, chat-templated by a stock `fb8774a7` llama-server), same target (Qwen3-32B Q4_K_M, 64 layers) and
draft (Qwen3-1.7B Q4_K_M, the draft #100's rule picked), greedy, 96 tokens, context 2048, K=3, calibration with a
never-veto gate and a plain probe step every 8 rounds, `train_margin_veto.py --label probe`, two ABBA halves of two
repeats, arm order reversed on the second repeat (`tools/abba_margin_veto.py`). Model hashes: `out32/model.sha256`.

- Hardware: NVIDIA GB10 (DGX Spark), full offload of target and draft on the same card. The runs were made in one
  exclusive window that held the host's GPU lock and had the co-tenant SGLang container stopped (the window script
  of the GB10 DFlash2 base-model receipt, PR #106); three llama.cpp servers of other work stayed loaded.
- Worker: main's `ls-worker-llamacpp` (no worker source changes here) on llama.cpp `fb8774a7` +
  `layer-splice/native/llama-cuda-verify.patch` with #95's dense GB10 split. Every calibration worker logged
  `verify_limit=4` (`out32-sync/admission-calib.txt`) and every worker of the final ABBA's second half logged
  `CUDA full-logit calibration passed`, `verify_limit=4` (`out32/admission-abba-b.txt`; the first half's logs were
  overwritten by the second, which reuses the session names).
- `out32-sync`: calibration, training and ABBA with fault 1 fixed (`ls_bench.py` sha256 `6701f6f9...`, the old
  trainer). `out32`: the ABBA with all three fixed (`ls_bench.py` `9253dea0...`, `train_margin_veto.py`
  `1e65a5e6...`), its gate trained on `out32-sync`'s calibration rounds (calibration runs never veto, so faults 2
  and 3 do not change them). `runtime.sha256` in each. Retraining on another host reproduces `out32/veto.json` to
  1e-15.
- A first attempt linked the worker against a llama build that predates #95. Its workers kept `verify_limit=1`,
  every speculative round cost four plain steps, and the trainer learned to veto everything. It was stopped and
  nothing from it is used; `run.sh calib` now stops at a worker without `verify_limit=4`.

## Numbers

`summarize.py` from #100 writes each `summary.json` from the 48 run reports (`--check` confirms both). Speed per arm
is decode tokens over decode seconds of all its runs.

Final (`out32/summary.json`):

| Prompt | plain tok/s | static | veto | static over plain | veto over plain |
|---|---:|---:|---:|---:|---:|
| ev-code | 10.39 | 22.24 | 21.02 | 2.14 | 2.02 |
| ev-reason | 10.03 | 20.43 | 21.41 | 2.04 | 2.13 |
| ev-edit | 10.42 | 21.24 | 22.67 | 2.04 | 2.18 |
| ev-sum | 10.59 | 16.21 | 16.34 | 1.53 | 1.54 |
| pooled | 10.35 | 19.74 | 20.04 | **1.91** | **1.94** |

Drafter kept in sync only (`out32-sync/summary.json`): plain 10.49, static 20.24 (1.93x), veto 19.08 (1.82x); veto
over static per repeat 0.953, 0.922, 0.948, 0.948.

Calibration (`out32-sync/rounds-cal-*.jsonl`): 128 speculative rounds, 30.5 % cost more than plain steps would have
at the probes' median 94.6 to 95.4 ms. Old trainer: in-sample threshold, 3.1 % vetoed in calibration. New trainer:
out-of-fold threshold, 4.7 % vetoed in calibration, 0 % on the panel.

Replay of fault 1 (`sync_replay.py ev-code`, CPU draft worker on the host, recorded target, tokens exact by
construction):

| Rounds | main `8e9b56f` | fault 1 fixed (`f411107`) | all three fixed (`5867fbe`) |
|---|---|---|---|
| static K=3 | 69 of 81 accepted | 69 of 81 | 69 of 81 |
| a probe step every 8 rounds | 66 of 81 | 66 of 81 | 66 of 81 |
| gate vetoes three rounds of four | 15 of 60 | 39 of 45 | (cannot veto twice in a row) |
| gate vetoes every other decision | 45 of 78 | | 57 of 78 |

On this stream the probe steps cost no acceptance even on main. `sync_replay.out`
holds the main and final runs; the three-in-four row was run at `f411107`'s `ls_bench.py` before fault 2 was fixed.

## Gates (#100's, unchanged)

| Gate | Final |
|---|---|
| 1. Every speculative run has plain decode's tokens | pass, 32 of 32 |
| 2. Workers log `verify_limit=4` | pass on every logged start |
| 3. Veto over plain above 1.00 pooled and on at least 3 of 4 prompts | pass, 1.94x, 4 of 4 |
| 4. Veto at or above static | pass, 1.015x on identical rounds |

## Not checked

- A pair where speculation often loses. Here the correct gate does nothing; a gain from the veto needs a
  draft/target pair or a prompt mix in which some rounds lose for a reason that carries across prompts.
- Other hosts, targets, sampling, and the serving path (these are `ls_bench` runs, as in #100).

## Reproduce

```sh
export R=<run dir, ns/ = this checkout> LLAMA=<patched fb8774a7 build>/bin STOCK=<stock fb8774a7 llama-server>
bash run.sh prep                                            # CPU: identities and tokenized prompts
bash run.sh panel        # inside an exclusive GPU window: calib, train, two ABBA halves
python3 ../2026-12-16-gb10-margin-veto/summarize.py out32 --check
```
