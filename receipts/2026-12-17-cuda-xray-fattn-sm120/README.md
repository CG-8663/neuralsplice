# CUDA x-ray + coreglass xray first-step on the 5060 Ti (sm_120a), fattn verify kernels

Date: 2026-12-17. Host: jw16mbp1-linux, RTX 5060 Ti 16 GB, CUDA 13.5.37 toolkit,
GPU idle (flock respected). Mandatory pre-patch analysis for the NeuralSplice 1.0
multi-x decode work (Joshua #13295 via Main, 21:07 CST).

## Method

- Extracted all 153 per-TU cubins from the patched build's
  `libggml-cuda.so` (llama.cpp fb8774a7 + llama-cuda-verify.patch,
  `llama-v/build-cuda`) with `cuobjdump -xelf all`.
- 27 cubins contain `flash_attn_ext*` kernels; each analyzed offline with
  `cuda-xray analyze --arch sm_120a` (SASS/PTX/register/occupancy; 27 JSON
  receipts, `cuda-xray-analyze/1`, 431 fattn kernel instantiations).
- Fed all 27 receipts to `coreglass xray` (unified ingest) for bottleneck
  attribution.

## Findings (coreglass xray over the 27 receipts)

- `flash_attn_ext_vec` instantiations span 105-240 registers; the 187-240-reg
  variants are flagged `occupancy cliff risk on sm_120a` (theoretical
  occupancy 16.67%, 256 threads/block, 1 barrier).
- `local_memory_spill_heuristic [high]` on one `flash_attn_ext_vec`
  instantiation (local-memory traffic / spills).
- `flash_attn_stream_k_fixup_*` and `flash_attn_combine_results`: no spills,
  but `global_coalescing_heuristic [medium]` (60-100% of global ops <= 32-bit,
  no 128-bit vector loads).
- The llama-cuda-verify patch splits 2..4-row verify batches into per-row
  launches so every row runs the exact kernel a single-row decode picks
  (lossless by construction); the measurable cost is N launches per op and
  the lost multi-row KV reuse. That cost is the remaining multi-x decode gap
  to quantify on a live profile (no ncu/nsys on jw16; only offline forensics
  ran here).

## Where this points

1. RTX 3090 (sm_86) multi-x single-stream is receipted for llama.cpp
   (`2026-12-16-rtx3090-qwen4-dflash2-managed`, 1.06x plain held-out) but
   PrismML is parity-only (`2026-12-16-rtx3090-prismml-ptq10-managed`):
   its worker runs single-row verify because `llama-cuda-verify.patch`
   conflicts with the PrismML `prism` branch
   (`git apply --check`: fattn.cu:921, ggml-cuda.cu:2243 fail; mmq-few.cu
   absent). Closing that cell needs the patch ported to the prism tree
   (the Q4 mul_mat hunks are dead there — PTQ1_0 has no Q4 mul_mat — so the
   port is fattn partition + splice_mode/proc-address plumbing only).
2. Any live 3090 panel needs >= 18 GiB free; the card is resident-loaded
   (josh-voice 27B on :8091 + qmd extraction). Only the extraction-server
   failover is pre-authorized; a josh-voice window needs Main's word.
