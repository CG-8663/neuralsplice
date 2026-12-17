# Apple M1 Max (Linux, Vulkan): why managed decode is lossless but not faster on Apple Silicon

Date: 2026-12-16. Host: m1max-host (MacBook Pro 16-inch, M1 Max, 64 GB), Linux 7.3.0-6-2-egpu-ARCH. Vulkan device
`Apple M1 Max (G13C C0)`, Mesa 26.3.0-devel Borealis (Honeykrisp), ICD pinned to `asahi_icd.aarch64.json`.
llama.cpp `fb8774a7` + `layer-splice/native/llama-cuda-verify.patch` (its llama-side hunks; no CUDA), built with
`-DGGML_VULKAN=ON` (`vk-build.sh`).

## Result

No speed claim. The earlier M2 Max composite run (Qwen4-35B-A3B, 64/64 token-exact, 0.983x pooled) was lossless
because the worker verifies hybrid models one row at a time (`verify_limit=1`). A K+1-row VERIFY then costs K+1
decodes: fewer rounds, but the same number of forward passes. On this backend, that serial path is the only lossless
choice today:

| Probe (`test_cuda_verify`: every logit of batched rows vs serial single-row decode, prefixes 48/90/128/255, widths 2-4) | Rows bit-identical |
|---|---:|
| Qwen4-35B-A3B r13 IQ2X-mix (42/42 offloaded) | **0/36** (`logs/qwen4-exact-plain.log`; 0/36 with `GGML_VK_DISABLE_COOPMAT=1` too, `logs/qwen4-exact-nocoopmat.log`) |
| Qwen3-0.6B Q8_0 (dense, no MoE, no GDN) | 0/36 (`logs/qwen3-exact-stock.log`) |
| the same, `GGML_VK_DISABLE_COOPMAT=1` | 0/36 |
| the same, flash attention off | 0/36 |

Batched rows are cheap here, so a lossless batched VERIFY would pay as it does on CUDA. Cost of one W-row decode,
255-token prefix, stock kernels, Qwen4 (`logs/qwen4-verify-cost.log`):

| W | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| ms | 38.75 | 50.44 | 63.46 | 75.40 |
| x one row | 1.00 | 1.30 | 1.64 | 1.95 |

The RTX 3090 measures 1.99x at W = 4 with its exact split kernels (`../2026-12-16-rtx3090-qwen4-dflash2-managed`).

## Where the rows diverge (localized)

`vk-firstdiff.cpp` captures every F32 graph node's token-0 output (`cb_eval`, which runs the graph unfused) for a
1-row and a 2-row decode at the same position, and prints the first node that differs.

1. **Flash attention.** On stock Vulkan the first differing node of Qwen3-0.6B is layer 0 `FLASH_ATTN_EXT`; every node
   before it is bit-identical (`logs/qwen3-firstdiff-stock.log`). With a scratch per-query split (`vk-fa-split.py`,
   gated by `LS_VK_VERIFY=1`: each query row runs the kernel a single-row decode picks, as the CUDA patch does), no
   node differs (`logs/qwen3-firstdiff-fa-split.log`). The fused graph is still 1 ULP off at logit 0
   (`logs/qwen3-exact-fa-split.log`, 10/36; that build also skips chain fusions for 2-9 row nodes, `vk-fuse-skip.py`).
2. **ADD+RMS_NORM partials fusion.** The backend fuses ADD and RMS_NORM through partial sums only when the RMS_NORM
   has one row (`ggml_nrows(...) == 1`). A single-row decode therefore reduces the norm in a different order from a
   verify row. Disabling that one fusion gives the same result as disabling all fusion: **27/36**, with every row at
   prefixes 48/90/128 bit-identical (`logs/qwen3-exact-fa-split-no-add-rms.log`, `logs/qwen3-exact-fa-split-nofusion.log`).
3. **KV pad boundary.** The 9 remaining failures are all at prefix 255: that batch crosses the 256-cell KV pad, so its
   attention runs over a longer KV than the serial row did. The dense CUDA path already submits VERIFY per pad block
   (`kv_block_rows` in `cuda_verify.h`); a Vulkan admission needs the same submission rule on the Qwen4 path.
4. **Qwen4-specific ops.** With fixes 1 and 2, Qwen4's first real divergence (after the recurrent state writes, which
   differ by design) is a 1-ULP `MUL_MAT` with 260 outputs, an F32/BF16 projection that takes the multi-column kernel
   (`logs/qwen4-firstdiff-fa-split-no-add-rms.log`). The CUDA patch loops rows for exactly this case. The 1-row and
   2-row graphs also differ by one node (4710 vs 4709); MoE `MUL_MAT_ID` and the GDN multi-token path are not
   localized yet.

`vulkan-verify-diagnostic.diff` is the scratch edit used for items 1-2 (env-gated, diagnostic only; not proposed for
merge). Single-row decode is unchanged unless `LS_VK_VERIFY`/`LS_VK_NO_ADD_RMS` is set.

## What a lossless Apple speedup needs

A Vulkan counterpart of the CUDA split VERIFY, admitted only by the worker's existing full-logit and rollback
calibration: per-query flash attention (item 1), verify rows that reproduce the single-row ADD+RMS reduction (item 2;
turning the fusion off for both arms would change single-row arithmetic against stock), per-row F32/BF16 projections
(item 4), per-pad-block submission (item 3), then MoE and GDN. Then `test_cuda_verify` 36/36 and 16/16 rollbacks on
the Apple GPU before any ABBA.

## Host and binaries

- Stock-kernel rows (Qwen4 0/36, cost, Qwen3 0/36): `libggml-vulkan.so` ee4481c6... (`runtime.sha256`, first build).
  `test_cuda_verify` was rebuilt once after the UMA fix in this branch (the Apple GPU reports as
  `GGML_BACKEND_DEVICE_TYPE_IGPU`): 87b1a9ce...
- Diagnostic rows: `libggml-vulkan.so` 037fc347... (stock tree + `vulkan-verify-diagnostic.diff`), `vk-firstdiff`
  89bf0be7..., `verify-cost` addeebd9....
- Model: `cos401-qwen4-35b-jwcore-r13-IQ2X-mix.gguf` (19.6 GB; `per_layer_token_embd` 10.99 GB stays on CPU, Vulkan0
  6.88 GB). The 33.5 GB Q4_K_M of the same merge was tried first and is not used: with mmap on unified memory the
  page cache plus the GPU copies exceeded RAM next to other lanes' work.
- The first attempt (14:17Z) hung in D state: the host's kswapd was blocked on a hung NFS mount
  (`/mnt/ergo-weights`). It was reported and the host was rebooted (boot `183f8cee...`); every row above is from that
  boot. Every GPU command ran under `flock m1-gpu.lock`.

## Not checked

- The M2 Max (m2-host) and the M5 Max: the M2 was unreachable on both routes during this window; the M5 refuses this
  lane. The kernel paths are the same Honeykrisp driver and llama.cpp Vulkan backend; per-chip results may differ.
- The omarchy-mlx worker (`layersplice/worker_omlx.py`): it implements the VERIFY op but its capabilities keep
  `verify: false`. MLX picks different kernels for one row and several rows (qmv/qmm), so its batched exactness needs
  the same probe; not run.
