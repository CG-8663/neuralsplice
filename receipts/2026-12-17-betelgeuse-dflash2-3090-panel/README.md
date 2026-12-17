# Betelgeuse DFlash2 on the RTX 3090: 12-prompt panel audit of the 2.69x claim

Follow-up to `receipts/2026-12-17-betelgeuse-dflash2-3090/` (the multi-prompt panel audit). That receipt
reported 2.69x (102.71 vs 38.18 tok/s) from **one prompt, one run per arm, no ABBA** — its own limits
section discloses this. This receipt runs the audit the launch claim needed: 12 previously-unseen
prompts, both arms, position-controlled.

Engine, card, model, drafter and CPU-expert regime are identical to the prior receipt (`bel-server`
0.10.0 `c4a4d2fb`, RTX 3090 24 GB, `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` two-shard GGUF,
`Qwen4-35B-A3B-DFlash2-MXFP4` Sagittarius-A drafter).

## Design

`panel-driver.sh`: stop the host's normal model service; three server boots —
`plain-a` (prompts 0-5), `spec` (all 12, flags
`-md DFlash2 --spec-type draft-dflash2 -ngld all -ctkd bf16 -ctvd bf16
--spec-draft-adaptive --spec-verify sequential`), `plain-b` (prompts 6-11). A 48-token
throwaway warm request follows each boot. Greedy, `max_tokens=256`, `cache_prompt=false`,
`/v1/completions`. Per-prompt byte compare of `choices[0].text`; decode tok/s is
`timings.predicted_per_second`. ABBA note: prompts 0-5 got plain in block 1 / spec in block 2;
prompts 6-11 got spec in block 2 / plain in block 3. Load average 4-8 throughout from unrelated jobs.

## Result

**12/12 prompts byte-identical** between the spec and plain arms (exact longest-prefix + full-length
match on all 12). **Matched spec/plain ratio: 0.87x** as a ratio of the 12-prompt decode medians
(the engine table's convention); per-prompt matched ratios run 0.70-1.11,
median 0.848x. The 2.69x headline does not hold across a panel.

| metric | value |
|---|---:|
| plain decode tok/s, median of 12 | **102.21** |
| spec decode tok/s, median of 12 | **88.58** |
| matched spec/plain, median | **0.848x** |
| matched spec/plain, mean | 0.872x |
| draft tokens offered / accepted | 3383 / 1808 = **53.4%** |
| prompts byte-identical | **12/12** |
| plain first-position median (block 1, cold) | 96.78 |
| spec second-position median | 96.12 |
| spec second-position median (prompts 6-11) | 83.82 |
| plain third-position median (block 3, warmest) | 111.98 |

The ordering explains the original number: the first receipt's plain arm ran cold (38.18 tok/s,
right after a 190 s model load, host at higher load) and its spec arm ran warm (102.71). Here,
cold-vs-warm spread inside each arm is ~96.8 first-block vs ~112.0 third-block — about 1.16x of
position effect. Remove the artifact and spec is *slower* than plain in both positions it occupied:
96.12 spec after a warm boot vs 96.78 plain cold, and 83.82 spec vs 111.98 plain late. Draft
acceptance (53%) is real and the verify overhead exceeds its yield in the CPU-expert regime —
consistent with `docs/moe-verify-cost-model.md` predicting ~1.06-1.75x only under better
acceptance than this prompt mix produced.

## What survives / what changes

- **Token-exactness claim stands, strengthened**: 12/12 byte-identical with sequential verify, up
  from 1/1. Sequential verify remains the parity mode; batched verify is still not bitwise.
- **Speed claim does not hold**: update every consumer of the 2.69x number to the panel median
  0.87x (88.58 vs 102.21 tok/s). The honest table cell is a loss, same weight as the wins —
  matching how the 0.84x Vulkan M1 Max and 0.71x 5060 Ti DFlash2 rows are already reported.
- A spec arm that wins needs higher draft acceptance than 53% or a cheaper verify; neither held on
  this prompt mix in the CPU-expert regime.

## Limits

- Each prompt saw plain in exactly one of the two plain blocks (design kept total boots at 3); a
  fully paired per-prompt ABBA with 24 boots was outside the tenancy window. Position is
  controlled at the block level, not per-prompt.
- tok/s here is `predicted_per_second` over 256 generated tokens; TTFT/prefill excluded.
- 12 prompts, one run each; per-prompt variance not estimated beyond the block-position medians.
- `systemd` service restored after the window (see driver `trap cleanup`).
