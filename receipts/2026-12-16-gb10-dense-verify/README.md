# Batched CUDA VERIFY for dense Qwen3 on a DGX Spark GB10: two causes of inexact rows, fixed

Result: on GB10 a dense Qwen3 Q4_K_M target now passes the worker's bit-identity calibration and verifies four
rows per pass (`verify_limit=4`). Before, every dense worker on this card logged `calibration failed`,
`verify_limit=1`, so speculation verified each drafted token in its own pass and ran at 0.38x to 0.49x of
plain decode. Output was exact before and after; only the speed was lost.

## What was wrong

Both causes showed only on GB10. Dense targets were already admitted on an RTX 5060 Ti and an RTX 5090 without
these changes (`docs/BENCHMARKS.md`, `receipts/2026-12-15-frozen4q3c-verifylimit.md`).

1. **MMVQ warp count.** On the GB10 table a one-column quantized mat-vec launch uses a different warp count
   than a 2 to 4 column launch, so the two add their terms in a different order. `llama-cuda-verify.patch`
   already splits such launches into one-column configurations, but only in the Qwen4 mode
   (`ggml_cuda_splice_q4()`). Dense verify never sets that mode. Change: the same split when the device table
   is the GB10 one and `ggml_cuda_splice_verify()` is on. One condition in `mmvq.cu`; other tables keep
   today's dispatch.
2. **KV pad block.** llama.cpp pads the attention's KV length to 256 cells. The row at position 1023 sees a
   1024-cell cache when decoded alone and a 1280-cell cache inside a batch that reaches position 1024. With
   change 1 in place the calibration still failed, and only at the probe that starts at position 1023. Change:
   the dense CUDA worker ends each physical VERIFY with the row that fills a pad block
   (`kv_block_rows` in `cuda_verify.h`), does not pad a short VERIFY across one, and calibrates the same way.
   A boundary comes once per 256 tokens and costs at most one extra pass. The Qwen4 ring path is unchanged:
   its rollback needs the whole last batch.

   The flash-attention vec kernel picks its number of parallel blocks from the padded KV length
   (`fattn-common.cuh`), which fits this failure. That reading was not isolated further; the measured fact is
   that rows inside one pad block are bit-identical and the row at the boundary was not.

## Measurements

Hardware: NVIDIA GB10 (DGX Spark), CUDA cc 12.1, unified memory, full offload. Backend: clean llama.cpp
`fb8774a7` + `llama-cuda-verify.patch`, CUDA arch 121 (`build.sh`). Models: Qwen3-32B Q4_K_M (64 layers,
sha256 `efd971561896866f...`), a Qwen3-14B Q4_K_M fine-tune (40 layers, `d6409cfd2fdeead4...`), and
Qwen4-35B-A3B Q4_K_M for the regression (the model of `receipts/2026-12-15-gb10-q4km-heldout-split-verify`).

| Check | Before | After |
|---|---|---|
| Worker startup calibration, Qwen3-32B (prefixes 48, 255, 1023; widths 2 to 4) | 27 of 27 rows differ, `verify_limit=1` | change 1 alone: 9 differ, all at prefix 1023. With change 2: `calibration passed`, `verify_limit=4` on every logged start of the panel (24) |
| Worker startup calibration, Qwen3-14B | 27 of 27 rows differ, `verify_limit=1` | 0 differ, `calibration passed`, `verify_limit=4` |
| `test_cuda_verify`, Qwen3-14B (prefixes 48, 90, 128, 255) | not run | 36/36 rows bit-identical |
| `test_cuda_verify`, Qwen3-32B | not run | 36/36 rows bit-identical |
| `test_cuda_verify`, Qwen4-35B-A3B: plain, `--ngram8`, `--resident` | 36/36, 176/176, 176/176 + 16/16 rollbacks (the cited receipt) | 36/36, 176/176, 176/176 + 16/16 rollbacks |
| Static K=3 speculation over plain, Qwen3-32B + 4B draft, one prompt | 3.39 vs 9.01 tok/s (0.38x) | 13.12 vs 10.55 tok/s (1.24x) |
| Static K=3 speculation over plain, Qwen3-32B + 1.7B draft, held-out panel | not run | 18.70 vs 10.19 tok/s (1.84x), 16 of 16 runs token-identical ([panel](../2026-12-16-gb10-margin-veto/README.md)) |
| Static K=3 speculation over plain, Qwen3-14B + 4B draft, one prompt | 9.96 vs 20.13 tok/s (0.49x) | 22.97 vs 24.53 tok/s (0.94x) |
| Static K=3 speculation over plain, Qwen3-14B + 1.7B draft, held-out panel | not run | 34.06 vs 23.88 tok/s (1.43x), 16 of 16 runs token-identical ([panel](../2026-12-16-gb10-margin-veto/README.md)) |

Each speed row compares runs of one session. The plain baseline differs between sessions (other tenants on the
host, a different worker build), so read the ratios, not the absolute speeds, across rows.

Evidence: `before/calibration-qwen3-32b.log` and `before/calibration-qwen3-14b.log` (every FAIL line of the
failing calibrations, from a worker built with the patch as on main), `before/probe-*.json` (the four ls_bench
reports behind the 0.38x and 0.49x rows), `after.log` (the result lines of `exact.sh dense`, `exact.sh q4` and
of the 14B worker's startup calibration). The 32B worker's admission lines are in the panel receipt
(`admission-abba-b-32b.txt`), and `test_cuda_verify` does not probe the 1023 boundary; the worker's own
calibration does.

## Not done

- Qwen4 at a deep pad boundary. Its calibration probes prefixes 48 and 255 only and was left as it is.
- Other dense shapes. The worker still admits only qwen3 Q4_K_M with 8 KV heads and 128-wide keys and values.

## Reproduce

```sh
bash build.sh tree && bash build.sh build        # paths at the top of the script
bash exact.sh dense && bash exact.sh q4          # refuses while another benchmark is on the card
```

A dense worker prints its own verdict at startup (`CUDA full-logit calibration passed`, `verify_limit=4`).
