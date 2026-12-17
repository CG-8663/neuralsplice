# CUDA x-ray + coreglass xray first-step on the 5060 Ti (sm_120a), fattn verify kernels

Date: 2026-12-17. Host: RTX 5060 Ti 16 GB under Linux, CUDA 13.5.37 toolkit,
GPU idle (flock respected). Mandatory pre-patch analysis for the NeuralSplice 1.0
multi-x decode work (Joshua #13295 via Main, 21:07 CST).

## Method

- Extracted all 153 per-TU cubins from the patched build's
  `libggml-cuda.so` (llama.cpp fb8774a7 + llama-cuda-verify.patch,
  `llama-v/build-cuda`) with `cuobjdump -xelf all`.
- 27 cubins contain `flash_attn_ext*` kernels; each analyzed offline with
  `cuda-xray analyze --arch sm_120a` (SASS/PTX/register/occupancy; 27 JSON
  receipts, `cuda-xray-analyze/1`, 431 fattn kernel instantiations). Two
  representative receipts are committed here: `kx1.json` (F16 KV, D=64/128/256: the
  D=256 instances are the Qwen4 verify path's) and `kx26.json` (a quantized-KV
  family this model does not use);
  the other 25 are regenerable with the commands above and omitted for size.
- Fed all 27 receipts to `coreglass xray` (unified ingest) for bottleneck
  attribution.

## Findings (coreglass xray over the 27 receipts)

- `flash_attn_ext_vec` instantiations span 24-255 registers across the 27 cubins; the 187-240-reg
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
  to quantify on a live profile (no ncu/nsys on the host; only offline forensics
  ran here).

## Where this points

See `fattn-decision.md` (no fattn patch: the flagged cliffs are off the verify
path) and `prism-port-status.md` (the PrismML port is incomplete: 3 of 19
patch files adapted, the exactness calibration refused the split path).
