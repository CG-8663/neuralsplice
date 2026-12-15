# frozen4q3 — Tier-2 Neural Conductor wall-clock ABBA (CloudRift RTX 5090)

Date: 2026-12-15 ~01:57-02:10 UTC. Host: CloudRift `way-proof3-tier2`
(a11b95c4-f825-11f1-ac2f-ff778fab80f7), rtx59-7-48-750-xam.1, Ubuntu noble
gpu-580 image, driver 580.13. Single GPU, CUDA_VISIBLE_DEVICES=0.

## Pair

- Target: `Qwen3-14B-Q4_K_M.gguf` (ggml-org/Qwen3-14B-GGUF),
  sha256 5ff1fe7a07aebc8d090682d01b17cf268a1b4680c6477050ce75a600aecb9efb,
  9,001,753,376 B, dense 14.0B, arch qwen3, vocab 151936.
- Draft: `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`
  (lmstudio-community/Qwen3-4B-Instruct-2507-GGUF),
  sha256 8cdb57cbb880d313736a9bc4e3d3d2485f145b5e19cf33783746e753e82641fc,
  2,497,280,448 B, dense 4.0B.
- `auto_router.compatible_draft` verified True at run time (same arch
  family qwen3, vocab 151936, identical tokenizer_fp
  5862a784b8940692557c326d3fcc1ab21ab33e37). specsplit k=4.

## Why not Qwen4-35B-A3B (first attempt, frozen4/)

The frozen4 harness first ran the intended Qwen4-35B-A3B-iq3xxs pair.
natorig and the native `--spec-type draft-dflash` arm completed (96 rows),
but both splice arms refused at draft admission:
`[splice] incompatible draft format, architecture or tokenizer`.
The only matching-vocab Qwen4 drafts are specialized drafter heads
(DFlash2 arch=`dflash`, MTP heads) — `compatible_draft` requires a
dense same-family model and the door's specsplit draft worker cannot run
a dflash/mtp head standalone. decide() keeps MoE targets monolith without
a draft_path, so no specsplit (and nothing for the conductor to steer)
is possible on this pair today. Qwen3-14B+4B is the proven frozen3 pair
and satisfies "large asymmetric target pair".

## Arms (8 legs, ABBA: natorig,spec,t1,t2 then t2,t1,spec,natorig)

- natorig: llama-server plain, LS_CUDA_VERIFY=0
- spec: llama-server --spec-type draft-simple --model-draft draft.gguf
- t1: splice_cli serve --splice-only --metacontroller online --meta-max-k 3
  --draft draft.gguf --draft-op --spec-k 4 (door route, specsplit on llamacpp)
- t2: same + --tier2-shm /tmp/nsbench/t2-advisory.shm, supervised worker
  `python -m tier2_ane.worker --pkg tier2-ane/artifacts/h13 --backend cpu
  --cadence-ms 20` spawned per leg (processed=1053 inferences total).
- 24 prompts x 2 reps x 128 max_tokens, temp 0, cache_prompt=false.
  Prompt template `<|im_start|>user\n...` is qwen4-style BUT qwen3-14b
  still answered coherently (ChatML is shared); ids recorded per row.

## Results (median tok/s, n=48 pooled per arm; per-leg medians)

| arm | leg medians | pooled median | pooled mean |
|---|---|---|---|
| natorig | 149.4 / 149.4 | 149.4 | 149.2 |
| spec (native draft-simple) | 136.1 / 139.2 | 137.7 | 138.8 |
| t1 (door+conductor) | 86.9 / 87.8 | 87.5 | 91.4 |
| t2 (door+conductor+tier2) | 86.1 / 86.0 | 86.0 | 90.8 |

Spec decode engaged on the door route: stats show spec.offered=130,
accepted=88, accept_rate=0.677 per request window; metacontroller online,
mean_k=2.83, k_range [0,3], 46 decide steps, tier2_polls=46,
**tier2_overrides=0**, tier2_stale=1.

## Verdict: NO wall-clock win — honest negative

- Native draft-simple spec decode LOSES to plain decode on this pair
  (137.7 vs 149.4, -8%) — draft+verify overhead exceeds acceptance gains
  at 14B/4B on RTX 5090.
- The splice door route is ~42% slower than native llama-server
  (87.5 vs 149.4) despite 68% draft acceptance — door/worker IPC and
  pipeline overhead dominates at this size.
- Tier-2 advisory produced ZERO overrides in 46 polls: t2 == t1 within
  noise (86.0 vs 87.5, -1.7%). The h13 CPU package never changed a
  conductor decision on this workload.
- Parity: token ids prefix-identical across all arms; door arms emit
  exactly one fewer trailing token than native (EOG-count convention,
  firstdiff at final index only) — disclosed, not divergence.

## Artifacts

- rows.jsonl (192 rows, ids+wall+stats per request): committed at
  receipts/2026-12-15-frozen4q3-rows.jsonl; manifest at
  receipts/2026-12-15-frozen4q3-manifest.json. The frozen4q3c rerun
  (verify_limit=4) has its own committed rows/manifest alongside.
- leg3/leg4-tier2worker.log were VM-local and wiped at watchdog; the
  tier2 stats they evidenced are summarized in the rows' stats fields.
- Harness ran on the rented VM and was wiped at teardown; the frozen4/
  dir there held the aborted Qwen4 attempt.

## NOT CHECKED / follow-ups

- tier2_overrides=0 may mean the h13 policy never disagreed with Neural
  Reflex on this prompt mix, or the advisory signal is too weak at
  cadence-ms 20 — needs a workload where conductor actions actually vary.
- spec arm used draft-simple; draft-dflash has no qwen3 equivalent.
- Single run, single GPU, no thermal control; medians over 48 rows/arm.
