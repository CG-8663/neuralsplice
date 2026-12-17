# Decision: no fattn register patch on the 5060 Ti without a timed profile

Follow-up to README.md in this directory. Question: should the flagged
`flash_attn_ext_vec` register/occupancy cliff on sm_120a be patched for the
Qwen4 multi-x verify path?

## Which instances the verify path launches (corrected)

The model's metadata says `attention.key_length = value_length = 256`,
`head_count = 16`, `head_count_kv = 2`, K/V cache F16 (ggml type 1). So the
verify path launches the D=256, F16 `flash_attn_ext_vec` family. From
`kx1.json` (cuda-xray analyze, sm_120a):

| D | ncols | registers | local memory |
|---|---|---|---|
| 256 | 1 | 213, 234, 234 | 0 |
| 256 | 2 | 251, 255 | 0 |

(An earlier draft of this note said head 128 / 143-199 registers; that was an
assumption about the model, not a reading of its metadata, and is withdrawn.
`kx26.json` is a quantized-KV family, ggml type 43, which this model does not
use.)

## What is established

- The on-path kernels sit at 213-255 registers per thread, at or near the
  255-register ceiling. At 256 threads/block that is 1 resident block per SM
  (16.67% theoretical occupancy), which is the cliff the x-ray flagged.
- No local-memory traffic on these instances (`local_mem_bytes = 0`): they do
  not spill today. The `[high]` spill flag belongs to a different instantiation
  (the 25 omitted receipts; regenerable with the README commands).

## What is NOT established

- That occupancy or registers limit the managed round. With `head_count_kv = 2`
  and a few hundred KV positions the vec kernel launches a small grid (on the
  order of heads x KV tiles) on a 36-SM part, so per-SM occupancy may not be the
  limiter at all; a latency-bound tiny grid would look the same on paper.
- fattn's share of the round time. No timed per-kernel profile exists: `ncu` /
  `nsys` are not installed on the host, and the panel's `verify_us` is the whole
  forward, not fattn alone. An earlier draft's "fattn is a small slice" was
  reasoning, not a measurement.

## Decision

No kernel patch ships from this analysis. Reducing registers on a no-spill
kernel risks the lossless guarantee (different accumulation/tiling) for an
unmeasured gain. Re-open with a timed per-kernel profile (install nsight
compute or use CUPTI activity tracing); patch only if fattn is a measurable
share of the managed round, and re-run the exactness calibration after.
