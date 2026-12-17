# Apple M1 Max (Vulkan): Qwen4 split VERIFY admitted, managed decode lossless at 0.84x plain

Date: 2026-12-16. Host: m1max-host-linux, built-in Apple M1 Max GPU through the aurora (asahi) ICD only —
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`, so the Arc Pro B60 eGPU and the
RTX 5060 Ti on the same host were never opened. One `m1-gpu.lock` for the whole run.

## Result

`ggml_vk_splice_q4_v1` lets the worker admit Qwen4 split VERIFY behind its load-time calibration, and
the public DFlash2 drafter runs managed decode against it:

- **84/84 legs token-identical** to the stock llama-server greedy reference — 72 independent
  decode legs plus the 12 S0 stock-reference legs (`run/rows.json`, `run/receipt.json`:
  `identical: 84`, `differing: []`; the drive rule stops a leg before the end-of-generation
  token stock returns).
- Live managed gate at K=3 and K=7 chained VERIFY blocks before the panel: `live-managed-k3.log`,
  `live-managed-k7.log` — 3 prompts x 128 raw IDs identical to the drafter-free serial worker,
  plus managed/plain/rollback/drive/door modes.
- **Speed is a loss on this GPU**: pooled managed 22.94 tok/s vs plain 27.36 tok/s vs stock 27.22
  (`speedup` 0.8387, pairs 0.8383/0.8391, fastest legs 0.8521). `managed_ms_per_round` is
  draft 5.1 ms + verify 50.0 ms: one round commits 1.26 tokens at ~55 ms, about 1.5 plain
  decodes. Consistent with `receipts/2026-12-16-m1max-vulkan-verify-exactness` ("lossless but not
  faster") — the load-time calibration keeps the mode off here; this run forced it on to prove
  exactness.
- `pedit-3` decodes zero tokens in the A and B arms (the prompt ends generation immediately), so its
  per-prompt speedups are 0 by the zero-decode guards in `abba.py`; it still counts in parity.

## Run layout

- `pre.txt`, `panel.out`, `run/` — the ABBA panel: S0 S1 A1 B1 B2 A2 S2 + warm legs, PAIRS=2,
  SPEC_K=3, 12 prompts x 192 tokens. `run/meta.json` pins model `baab1b27…`, drafter `a03cca1d…`,
  panel `6cc229ef…`.
- `live-managed-k3.log`, `live-managed-k7.log` — the managed-decode live gate at this tree's binaries.
- `vk-*.sh`, `vk-*.cpp`, `vk-live-probe.py` — the harness (vk-build.sh, vk-exact.sh, vk-live.sh,
  vk-panel.sh, vk-dense-probe/vk-mmv-cols/vk-ringdiff/vk-rowdiff).

## Provenance note

`run/meta.json` records `commit: 2ce29266`, `tree_dirty: true`: the /dev/shm bundle checkout carried
the uncommitted `abba.py` GPU-proof edit (deferred DRM-fdinfo compute check when `nvidia-smi` cannot
prove residency — m1max-host's 5060 Ti reports 0 MiB for the Apple server). That edit is committed on this
branch, and `ls_worker_llamacpp.cpp`, `test_cuda_verify.cpp` and `llama-cuda-verify.patch` are
byte-identical between the tested tree and this head, so the binaries match what this PR ships.
`formal/lean/verify_pin.py` digests are updated at this head; the pinned Lean model (NeuralSplice/Ring)
was re-reviewed against this diff — it proves the rollback-ring recurrence, which the Vulkan
VERIFY path does not change.

## Not checked

- Any other Vulkan device: the calibration decides admission per host. The M1 Max-specific Q2_K/Q3_K
  n-column rounding workaround (`vk-mmv-cols.cpp` measured only those two types) may be unnecessary
  or insufficient on other GPUs.
- A drafter that actually wins on this GPU: DFlash2 drafts 5.1 ms/round and earns 0.26 accepted
  tokens/round; verify is the cost.
