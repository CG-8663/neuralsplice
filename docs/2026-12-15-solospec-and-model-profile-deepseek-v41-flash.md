# Intake 2026-12-15: SoloSpec self-speculative drafting + DeepSeek-V4.1-Flash-1214 model profile

Joshua #12646 + #12648. Two additions: (a) SoloSpec on the self-speculative
roadmap alongside MTPLX, (b) a DeepSeek-V4.1-Flash-1214 model-profile entry
so 64–128 GB Macs/Sparks can serve it.

## SoloSpec (NVlabs/SoloSpec; Apache-2.0 in `modelopt.torch.speculative`)

- **What it is:** LoRA adapter on the frozen target turns the model into its
  own drafter — LiteTree tree proposals, one verify pass, lossless by
  construction (verifier is the target itself). No second draft model and
  no draft-model KV to trim — same structural advantage as MTPLX's MTP
  heads, for models without MTP heads.
- **Measured (upstream):** 3.53x at 16K on RTX PRO 6000; i10X's independent
  check lands roughly ~3x on GB300-class hardware — hardware-class
  dependent, not a constant.
- **Fit:** qwen4_moe / qwen3_5 family. On Apple UMA, the adapter riding
  inside the resident model's memory plan removes the second-draft-model
  cost that killed the 27B-hybrid spec path — same reason MTP-head drafting
  is attractive in spec-fabric.
- **Roadmap slot:** next to MTPLX in the self-speculative intake list; the
  LiteTree implementation is a public reference for tree-shaped proposals
  verified in one pass. SelfForge-35B adapter head spec lives in
  omarchy-mplus-private `docs/research/2026-12-15-selfforge-35b-solospec-head.md`.

## Model profile: DeepSeek-V4.1-Flash-1214 (GSQ-RCO GGUF, MIT)

- **Artifact:** `AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF`.
- **Hardware floor:** 12 GB GPU + 64 GB RAM + ~110 GB SSD, using Engram
  SSD offload through llama.cpp GGUF.
- **Tier mapping:** on-demand cell on 64 GB Macs/Sparks; more of the MoE
  resident on 128 GB. Slow, greedy-only gateway pattern — long-context
  review passes, not interactive decode. AD-MXFP4 builds (261–433 GB)
  stay cluster-only.
- **Family gate:** `DeepSeek V3/V4/MLA` is already named in
  `SPLICE-REQUIREMENTS.md` line 16; this entry is the concrete profile for
  the first checkpoint we can actually size onto the fleet.
