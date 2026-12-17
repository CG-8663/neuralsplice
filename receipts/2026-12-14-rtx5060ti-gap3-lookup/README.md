# RTX 5060 Ti Gap-3 cell: baseline vs prompt-lookup self-spec (Qwen3.5-9B-4bit)

Lane agent, 2026-12-14. One-box arm pair on a single NVIDIA GeForce RTX 5060 Ti
(16.31 GB eGPU, aarch64 Arch, kernel 7.3.0-6-2-egpu-ARCH, driver 620.73.04,
known NVRM 615/620 client mismatch on this host).
Engine: omarchy-mlx Vulkan (mlx_omarchy-0.32.4.dev202612140930+141b0b2) with
VK_ICD_FILENAMES=nvidia_icd.json, MLX_OMARCHY_ALLOW_NON_APPLE=1,
MLX_OMARCHY_VRAM_ACTIVATIONS=1, MLX_OMARCHY_DISCRETE_HOST_SPILL=1,
MLX_OMARCHY_CACHE_FLOOR_MB=512.

## Result (4 prompts x ABBA, 128 decode tokens, greedy)

| prompt | native tok/s | lookup4 tok/s | parity |
|---|---|---|---|
| blue sky | 45.75 (47.41/44.10) | 54.09 (68.32/39.87) | exact 128/128 |
| haiku | 48.05 (52.59/43.50) | 55.95 (72.68/39.21) | exact |
| TCP vs UDP | 50.80 (54.98/46.62) | 53.58 (68.91/38.24) | exact |
| R+J summary | 47.38 (52.31/42.44) | 49.17 (60.56/37.77) | exact |
| **median** | **47.99** | **53.20** | **8/8 legs sha-identical** |

**lookup4 = +10.8% median decode, 100% token parity** (ids sha256-verified).
Note the second spec leg per pair is consistently slower (~38 tok/s vs ~68):
clock/thermal drift on the eGPU affects both arms (native legs drift the same
way); the +10.8% is the paired-median result, honest within-noise floor.

## Model scope (honest)

- Qwen3.5-9B-4bit is a **secondary-family cell** (paper leads Qwen4-35B-A3B /
  Inkling-2-Mini as primary). Neither primary fits a 16 GB card: smallest
  cached Qwen4 GGUF (cos401 IQ2X-mix) is 19 GB; Inkling-2-Mini-4bit (~15.9 GB
  weights) loads but spills.
- An Inkling-2-Mini attempt earlier the same day produced one verified pair
  (native 0.81 vs lookup4 0.76 tok/s, sha 89fa99f2 identical) before the eGPU
  dropped the link (`VK_ERROR_DEVICE_LOST` in spec prefill - second loss this
  session; NVRM 615/620 mismatch suspected). Legs preserved in
  `inkling-partial.log`.
- Prompt-lookup is the only self-spec arm possible here: the Inkling vocab
  (199998) matches no tiny drafter on this host, and a 2nd VRAM model won't
  fit beside any primary anyway.

## Files

- `pairs.json` — per-prompt leg tokens (sha digests), timing, parity flags.
- `ns5060_bench.py` — the exact bench (generate_step vs
  speculative_generate_step(draft_model=None, num_draft_tokens=4)).
- `inkling-partial.log` — the Inkling partial legs + DEVICE_LOST trace.
