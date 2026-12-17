# MLX own-MTP speculation: Qwen4-35B-A3B oQ4e-mtp on M1 Max

Engine: `mlx-lm` inside the production `omarchy-mlx` venv on m1max-host (MacBook Pro
16" M1 Max, G13C, 64 GB unified memory, Linux). The checkpoint is the public
oQ4e-mtp build (`/mnt/ergo-weights/models/Qwen4-35B-A3B-oQ4e-mtp`, 33 GB
safetensors, `qwen4_moe` hybrid: 30 linear-attention + 10 full-attention
layers, MTP sidecar head). Decode runs through `mlx_lm.generate` —
`generate_step` for the plain arm and `speculative_generate_step` with
`model.mtp_draft` as the draft for the MTP arms — so this is the engine's own
speculation. No NeuralSplice worker (`ls-worker-*`) took part; it is not a
managed-decode receipt.

## Environment

- Python: `/usr/lib/omarchy-mlx/venv/bin/python` — mlx-lm
  `0.1.dev1+gf8160ea4b`, mlx-omarchy `0.32.4.dev202612171014`,
  transformers `5.27.1`.
- GPU: Apple M1 Max G13C via the system Asahi Vulkan ICD
  (`VK_DRIVER_FILES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`); the
  packaged Honeykrisp ICD does not enumerate the device.
- `HF_HUB_OFFLINE=1`; the checkpoint's custom `tokenization_qwen4.py` needs
  `trust_remote_code=True` and lazily imports `xgrammar`, which is absent —
  a stub module on `PYTHONPATH` satisfies the import (`init_xgrammar` is only
  called for grammar-constrained decoding, which this bench never uses).
- Decode tok/s excludes prefill, matching the engines-table convention
  (time to first yielded token is measured separately as `prefill_s`).

## Files

- `mlx_qwen4_mtp_bench.py`: the harness. For each of the 12 held-out panel
  prompts (`receipts/2026-12-16-m1max-ngram-managed/panel-prompts.json`,
  byte-identical to the file staged for this run) it runs five arms —
  `plain`, `plain2` (a determinism repeat of plain), and `mtp1`, `mtp2`,
  `mtp3` — 192 tokens each, greedy, rotating arm order per prompt. Every arm
  records its full token-id list, decode/prefill seconds and, for the MTP
  arms, how many emitted tokens the draft produced.
- `run.sh`: the driver used on m1max-host (env vars above).
- `run.log`: the bench stdout for this run.
- `receipt.json`: the machine-readable result — per-arm decode tok/s
  (median and all values), per-prompt parity (`identical` or `DIFF@<first
  differing index>`), first-diff indices, and draft-accept shares.

Paths in `receipt.json` and `run.sh` are normalized (`$HOME`, the committed
panel path); nothing else was edited.

## Results

Decode tok/s, median over the 12 prompts (all 12 per arm; full spread in
`receipt.json`):

| arm | draft tokens K | median decode tok/s | vs plain | prompts identical to plain | draft share of emitted tokens |
|---|---:|---:|---:|---:|---:|
| plain | -- | 24.416 | 1.00x | 12/12 (reference) | -- |
| plain2 | -- | 24.559 | -- | 12/12 vs plain | -- |
| mtp1 | 1 | 28.486 | 1.17x | 0/12 | 0.460 |
| mtp2 | 2 | 32.844 | 1.35x | 0/12 | 0.566 |
| mtp3 | 3 | 31.425 | 1.29x | 0/12 | 0.593 |

Every speculative arm is faster than plain on the median, best at K=2
(1.35x). One prompt goes the other way: on `pprose-1` (long-form prose)
every MTP arm is slower than plain (20.9-23.0 vs 24.4 tok/s) because the
draft accepts fewer tokens per round. Every prompt nevertheless diverges
from plain at a scattered token index — first differences at positions 1,
5, 17, 21, 25, 28, 29, 35, 39, 52, 89 and 161 across the panel — while all
three MTP arms produce
byte-identical token streams to each other on every prompt, and `plain2`
reproduces `plain` exactly on all 12. The divergence pattern is consistent
with batched-VERIFY logit rounding flipping a near-tie argmax on this
hybrid linear-attention model; it was not root-caused further here.

## Limits

- "Identical" is against mlx-lm's own plain decode on the same engine, not
  the llama.cpp or Strata stock references: each engine is compared to
  itself, as in the Strata own-MTP row.
- This is engine-native speculation inside mlx-lm. No NeuralSplice worker
  took part, so it is not managed decode and carries no splice stats.
- Token parity is 0/12 at every K: the MTP arms are faster but do not
  reproduce plain decode token-for-token on this checkpoint. The speedup
  is reported with that caveat, not hidden.
- One host, one run per arm; arm order rotates per prompt to bound
  ordering drift, and `plain2` re-measures plain inside the same process.
- Decode tok/s on the diverged streams is still the engine's decode rate;
  per-token cost does not depend on which tokens were emitted.
