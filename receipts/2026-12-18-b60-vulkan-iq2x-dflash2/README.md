# Intel Arc Pro B60 (Vulkan): Qwen4-35B-A3B IQ2X, plain against DFlash2 speculation

Date 2026-12-18. One Intel Arc Pro B60 (BMG G21, 24 GB), Mesa 26.3.1 `vulkan-intel`, llama.cpp-derived `llama-server`
(build 1198, commit `fb8774a79`, Vulkan backend, `--spec-type draft-dflash2`), aarch64 Linux host. Only the B60 was visible
to the server (Intel ICD pinned, `GGML_VK_VISIBLE_DEVICES=0`); no other GPU was used.
Target: a 40-layer, 256-expert, 8-active Qwen4-A3B-class fine-tune at IQ2_XXS/IQ1_S mix (`IQ2X-mix`, 19,613,355,808 bytes,
18.26 GiB, 2.78 BPW; `ffn_*_exps` are IQ1_S, attention and shared experts IQ2_XXS/Q2_K/Q4_K/Q8_0).
Draft: `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (240,356,608 bytes, sha256 `a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac`).
Prompts: the sealed `frozen3` panel (`../2026-12-14-gap1b-frozen3-5090/frozen3-prompts.json`, sha256
`39c2160983d48ca5a8aed062eed85beda699a5464388b93f38eb8191b82865f1`, 12 prompts), greedy, 96 new tokens, one slot, context 4096,
`cache_prompt` off, flash attention on, all layers on the GPU.

## Result

| | tok/s (11 timed prompts; `guardrail_gen` ends after 1 token on every arm and is excluded) |
|---|---|
| plain, leg 1 / leg 4 | 4.615 / 4.621 (pooled over tokens; median 4.618) |
| DFlash2, N=4, leg 2 / leg 3 | 3.761 / 3.769 (pooled; median 3.770) |
| **DFlash2 over plain, pooled** | **0.815x** (strict ABBA: plain, spec, spec, plain; one fresh server per leg, one untimed request per server first) |
| draft acceptance, N=4 | 984 of 4,290 offered (22.9%), the same 492 / 2,145 on each spec leg |
| DFlash2 N=2, single leg (sensitivity, not ABBA) | 4.506 pooled, 0.976x of plain; acceptance 442 of 1,183 (37.4%) |

Speculation is **slower** than plain on this card at both draft lengths, so it must stay opt-in here.

Exactness (`abba/analysis.txt`, token ids from the server's own `return_tokens`):

- plain leg 1 against plain leg 4: **12 of 12** identical; spec leg 2 against spec leg 3: **12 of 12** identical. Both arms
  are deterministic on their own.
- plain against spec: **9 of 12** identical, against every plain/spec leg pair. Three prompts diverge, at the same token in
  every pair: `config_migrate` at index 18, `priority_matrix` at 65, `test_gen` at 71 (plain stops at 72 tokens, the speculative
  run continues to 96). The N=2 leg diverges on the same three prompts at the same indices, so the cause does not depend on the
  draft length. The speculative arm is therefore **not lossless on this backend**. The run does not isolate the cause; the
  profile shows the verify step takes different kernels than a one-token step (`MUL_MAT_ID` and `MUL_MAT_VEC` with 2 and 4 rows
  against `MUL_MAT_ID_VEC` and 1-row `MUL_MAT_VEC`), which would change reduction order, but I did not test that.

## Where plain decode time goes (`plain-decode-vulkan-timings.txt`, `plain-decode-families.txt`)

`GGML_VK_PERF_LOGGER=1`, frequency 12: one window of 12 graphs (9 one-token, 2 two-token, 1 four-token, inferred from the per-shape call counts) with 27,150 dispatches
and 2,362 ms of GPU timestamp time, mean 87 us per dispatch. That is about 2,260 dispatches and 197 ms of GPU time per graph,
against 216 ms of wall time per generated token (4.62 tok/s), so decode is GPU-side and dispatch-bound, not host-bound.
The graph is 5,390 nodes, 2 splits, all 42 layers on the card (`load-and-placement.txt`: 6,875 MiB of weights, 163 MiB of KV
and recurrent state, 156 MiB of compute buffer on the card). The 10,986 MiB `per_layer_token_embd` table stays in host
memory by design (lazy read); it is not in the GPU dispatch list above.

Share of the 2,362 ms (this window includes a few multi-row graphs; shares are the claim, not the milliseconds):

| family | dispatches | time | share | mean per dispatch |
|---|---:|---:|---:|---:|
| `MUL_MAT_VEC` quantized (IQ2_XXS, Q2_K, Q4_K, Q5_K, Q6_K, Q8_0) | 5,232 | 573 ms | 24.2% | 110 us |
| `RMS_NORM` and `RMS_NORM_MUL`, rows of 128 to 2,048 | 2,568 | 385 ms | 16.3% | 150 us |
| small elementwise (`SIGMOID`, `ADD`, `MUL`, `GLU`, `CONCAT`, `CPY`, `CONT`, `FILL`, `MULTI_ADD`) | 7,839 | 363 ms | 15.4% | 46 us |
| MoE `MUL_MAT_ID_VEC` (IQ1_S, gate/up and down) | 1,089 | 300 ms | 12.7% | 275 us |
| `MUL_MAT_ID` (IQ1_S, 2 and 4 rows) | 351 | 110 ms | 4.6% | 312 us |
| `SCALE` | 2,796 | 137 ms | 5.8% | 49 us |
| f32 router `MUL_MAT_VEC` (m=256, k=2,048, 2 MiB of weights) | 480 | 111 ms | 4.7% | 231 us |
| `FLASH_ATTN_EXT` | 120 | 73 ms | 3.1% | 610 us |
| `DSV4_HC_PRE/POST`, `GATED_DELTA_NET`, `LIGHTNING_INDEXER` | 2,400 | 114 ms | 4.8% | 48 us |

What the table says:

- A trivial elementwise dispatch costs 33 to 49 us on this card, so a graph of 2,260 dispatches has a floor of roughly 75 to
  110 ms before any arithmetic.
- Two families are far above that floor for the work they do: the norm kernels (150 us mean for a 128- to 2,048-wide row)
  and the f32 router (231 us for a 2 MiB matrix, which a 456 GB/s card reads in about 5 us). If both ran at 40 us per dispatch,
  GPU time would drop by about 282 ms and 92 ms of the 2,362 ms window, an upper bound of about 16% (an assumed 40 us floor, not
  a measurement). Neither is built here: they are changes to the `ggml-vulkan` shaders in the llama.cpp fork, not to this
  repository, and each needs its own bit-exact ABBA.
- The MoE expert kernels are 17% of time in total; they read 8 of 256 experts and run at 46 to 185 GFLOP/s.

## Not done

- No shader change, so no speedup claim. This receipt is a measured baseline, a negative speculative result, and a ranked
  list of levers.
- The spec-versus-plain mismatch is not root-caused, and the acceptance cannot be split between the drafter being trained for the
  stock model while the target here is a fine-tune at IQ1_S/IQ2_XXS, and the draft length.
- One target checkpoint, 12 prompts, 96 tokens, one ABBA block. No logit margins were captured, so whether the three
  divergences are near-ties is unknown. The N=2 row is one leg.
- The IQ2X target's sha256 was not computed (19.6 GB); its size is given instead.
- The first server in each leg pays a pipeline and PLE first-touch cost; the untimed warm request is meant to keep that out of the rows.

## Files

- `vk_dflash2_abba.py`: the harness (one `llama-server` per leg, `/completion`, ids and timings per request).
- `run_b60.sh`: B60-only launcher (Intel ICD pinned, GPU lock).
- `analyze_rows.py`: speed, acceptance and parity from `rows.jsonl`.
- `abba/`: `rows.jsonl` (every request, full ids), `run.out`, `analysis.txt`. `nmax2/rows.jsonl`: the N=2 leg.
- `plain-decode-vulkan-timings.txt`, `plain-decode-families.txt`, `vk_perf_families.py`: the per-op profile and its roll-up.
- `load-and-placement.txt`: device, free memory, offload and buffer sizes from the load log.
