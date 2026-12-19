# RTX 3090: Strata Q4Lite + DFlash2, 303.79 tok/s decode and 280.35 tok/s over buffered HTTP

The [12 input prompts](../2026-12-17-gb10-strata-mtp-panel/strata-prompts.txt)
match `panel_sha256` in [receipt.json](receipt.json). The capture used the name `prompts12.txt`.
Both arms used the managed worker. "Plain" means drafting disabled.
The streaming summary calls the upper middle observation the median (68.5 ms).
The midpoint of the two middle observations is 67.67 ms.

Date: 2026-12-19. GPU: NVIDIA GeForce RTX 3090 24 GB (`sm_86`, 82 SMs, 6 MiB L2, driver `595.112.07`, CUDA 13.2, 350 W TDP; see `card.txt`).

## Milestone Split (Decode vs Pooled 12-Prompt HTTP Client-Wall)

- **Pooled 12-prompt managed decode (`>= 300 tok/s` MET):** **`303.79 tok/s`** decode (**`302.21 tok/s`** pure 191-token post-prefill decode) vs `138.27 tok/s` plain (**`2.197x`**), `48/48` ABBA legs bit-identical and `12/12` cross-binary FNV-64 exact.
- **Pooled 12-prompt HTTP client-wall incl. prefill (`< 300 tok/s`, NOT YET `>= 300`):** **`280.35 tok/s`** buffered HTTP client-wall vs `133.22 tok/s` plain (**`2.104x`**), and **`272.08 tok/s`** live unbuffered streaming HTTP client-wall (`299.08 tok/s` post-TTFT decode, `68.5 ms` median TTFT, `12/12` `[DONE]`). Prefill + HTTP overhead averages `52.9 ms`/prompt (`54.0 ms` median, `37.2–68.9 ms` across the 12 prompts, ~`634 ms` total over 12 prompts).
- **Single-sample streaming chat (`POST /v1/chat/completions`, separate from the 12-prompt panel):** `387.94 tok/s` client-wall (`478.77 tok/s` post-TTFT decode, `96.0 ms` TTFT, 192 tokens, `done: true`).

## What This Measures

Full end-to-end NeuralSplice managed decode on one RTX 3090 serving `Qwen4-35B-A3B-Compact.strata` (`100.0%` of 10,240 routed experts resident in 8.00 GiB VRAM, 0 drive reads) + warm RAM-locked `Qwen4-35B-A3B-PLE-Q8_0.gguf` (`20.27 GiB` locked and pre-faulted in RAM before readiness, zero cold-paging illusion) + in-worker Q8_0 DFlash2 drafter (`qwen4-dflash2-q8-clean.pack`, `tree_n=8`, `draft_conf=0.95`, 0 MiB extra head VRAM via resident bit-plane `vhead_bp`).

The server launches via the default zero-flag path with **zero opt-in environment variables** (`STRATA_NV_Q4`, `STRATA_BW_Q4`, `STRATA_BW_Q4_EXACT`, `STRATA_BW_Q4_FAST` explicitly unset):

```bash
splice up Qwen4-35B-A3B-Compact.strata --port 18192
```

This starts `splice-core serve --managed-decode --engine strata --spec-k 7 --metacontroller off`, `ls-worker-strata-q4` over LSP1 shared memory (`LSP1_MANAGED` / `LSP1_MANAGED_DONE` / `LSP1_MANAGED_STATS` with inline UTF-8 pieces for both streaming and buffered calls, plus `LSP1_SEND_LOGITS` `[1,1,V]` fp16 logits for `temperature > 0`), and `layersplice.strata_tokenizer_srv`.

## Matched Interleaved ABBA Result (Live HTTP Front Door)

Warmup leg `S0` (discarded) followed by matched interleaved `A1, B1, B2, A2` over all 12 prompts in `prompts12.txt` × 192 greedy tokens (`temperature: 0.0`, persistent HTTP/1.1 keep-alive `POST /v1/completions` through `splice-core` on `:18192`, identical 1-call 8-token prefill warmup per server start).

- **Arm A (Plain direct):** `splice-core serve --engine strata --metacontroller off` (no `--managed-decode`, `mode: "managed-plain"`, `spec_decode_active: false`) + `ls-worker-strata-q4 --no-draft` over LSP1 SHM.
- **Arm B (NeuralSplice Managed Decode):** default `splice up Qwen4-35B-A3B-Compact.strata --port 18192` (`mode: "managed-decode"`, `spec_decode_active: true`, `--spec-k 7`, zero env vars).

| Leg | Arm | Parity vs `A1` | Cross-Binary FNV-64 | Decode (tok/s) | Pure Post-Prefill Decode (tok/s) | Pooled HTTP Client-Wall (tok/s) | Tok/rd | Mean ms/rd |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `S0` | Managed warmup (discarded) | 12/12 | 12/12 | 304.82 | 303.24 | 281.56 | 3.891 | 12.83 |
| `A1` | Plain direct (`A`) | 12/12 | 12/12 | 139.14 | 138.41 | 134.04 | 1.000 | — |
| `B1` | Managed decode (`B`) | 12/12 | 12/12 | **309.36** | **307.74** | **285.47** | 3.891 | 12.64 |
| `B2` | Managed decode (`B`) | 12/12 | 12/12 | **298.43** | **296.87** | **275.41** | 3.891 | 13.11 |
| `A2` | Plain direct (`A`) | 12/12 | 12/12 | 137.42 | 136.71 | 132.41 | 1.000 | — |

- **Pooled Plain (`A1+A2`):** `138.27 tok/s` decode (`137.55` pure 191-token post-prefill decode; `133.22 tok/s` pooled buffered HTTP client-wall including prefill + JSON).
- **Pooled NeuralSplice Managed Decode (`B1+B2`):** **`303.79 tok/s` decode** (**`302.21 tok/s`** pure 191-token post-prefill decode) and **`280.35 tok/s` pooled buffered HTTP client-wall** including prefill + JSON (`272.08 tok/s` pooled live unbuffered streaming HTTP client-wall across the 12 prompts, `299.08 tok/s` post-TTFT decode, `68.5 ms` median TTFT).
- **Speedup (`B / A`):** **`2.197x`** decode (`2.104x` pooled buffered HTTP client-wall including prefill).
- **Peak prompt:** `p03` at **`446.97 tok/s`** decode (`3.194x` plain) and **`397.63 tok/s`** buffered HTTP client-wall (`2.950x` plain).
- **Lossless parity:** **`48/48` ABBA legs bit-identical** (`A1 == B1 == B2 == A2`, 9,216/9,216 raw token IDs in `rows.json`) and **`12/12` cross-binary FNV-64 exact match** against the standalone `strata-q4-lite` Round 5 ground-truth hashes.

## Per-Prompt Breakdown (`B1+B2` vs `A1+A2`)

| Prompt | Input tok | FNV-64 (`A1 == B1 == B2 == A2`) | Plain Decode (tok/s) | Managed Decode (tok/s) | Decode Speedup | Managed HTTP Wall (tok/s) | Prefill+HTTP (ms) | Stream TTFT (ms) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `p00` | 74 | `3891037fff8d638c` | 136.85 | 388.85 | 2.841x | 347.39 | 58.9 | 68.6 |
| `p01` | 116 | `6be71a5b1735b70a` | 136.89 | 324.57 | 2.371x | 290.72 | 68.9 | 79.5 |
| `p02` | 67 | `2311e71cd3dd198f` | 138.91 | 260.28 | 1.874x | 242.32 | 54.7 | 66.3 |
| `p03` | 79 | `71efa5cca0eeeb53` | 139.93 | **446.97** | **3.194x** | **397.63** | 53.3 | 66.9 |
| `p04` | 71 | `d76286650adac7de` | 138.23 | 278.27 | 2.013x | 258.69 | 52.2 | 65.9 |
| `p05` | 77 | `e46302adb3ef8115` | 138.11 | 441.28 | 3.195x | 393.03 | 53.4 | 68.5 |
| `p06` | 94 | `808691adc75b8df6` | 139.41 | 425.35 | 3.051x | 376.95 | 58.0 | 75.4 |
| `p07` | 96 | `fc6572aef748b273` | 138.89 | 297.92 | 2.145x | 273.18 | 58.4 | 75.2 |
| `p08` | 111 | `55ca1671a33dc189` | 139.18 | 283.75 | 2.039x | 259.73 | 62.6 | 78.9 |
| `p09` | 43 | `aee499a8aa7c0bd9` | 136.17 | 213.35 | 1.567x | 204.85 | 37.3 | 53.2 |
| `p10` | 49 | `776ceaf634d7f1fe` | 138.47 | 226.29 | 1.634x | 216.25 | 39.4 | 55.5 |
| `p11` | 44 | `9e24ab1def8de463` | 138.35 | 280.07 | 2.024x | 265.65 | 37.2 | 51.1 |

## Live Managed & Positive-Temperature Verification (`e2e-5step.json`)

1. **Zero-env launch & warm RAM-locked PLE (`worker-B1.log`):** `splice up Qwen4-35B-A3B-Compact.strata --port 18192` booted with `bw=1 exact=1`, `experts 10240 VRAM (8.00 GiB), 0 host`, `PLE table locked+faulted in RAM (20.27 GiB)`, `tree_n=8, draft_conf=0.95, win7=1, win8=1`, and ready in `19.1 s` (`B1`) / `16.6 s` (`B2`).
2. **Health & `splice doctor` (`splice-doctor.json`):** `splice doctor --url http://127.0.0.1:18192` exited `0` with `{"ready": true, "model": "Qwen4-35B-A3B-Compact"}`; `GET /health` returned `{"status": "ok", "mode": "managed-decode", "engine": "strata", "respawn_fails": 0}`.
3. **Live unbuffered streaming (`stream-12p.json`):**
   - 12-prompt streaming `POST /v1/completions` (`stream: true`, unbuffered SSE frames flushed per token): `272.08 tok/s` pooled client-wall (including prefill), `299.08 tok/s` pooled post-TTFT decode, **`68.5 ms` median TTFT** (`51.1–79.5 ms`), `12/12` terminal `[DONE]`.
   - Single-sample streaming `POST /v1/chat/completions` (`stream: true`, OpenAI `messages` tokenized by `strata_tokenizer_srv`): `192` tokens, `192` SSE chunks, `96.0 ms` TTFT, `387.94 tok/s` client-wall (`478.77 tok/s` post-TTFT decode), `done: true`, coherent UTF-8 output.
4. **Matched ABBA & parity (`receipt.json`, `rows.json`):** `303.79 tok/s` decode vs `138.27 tok/s` plain (`2.197x`), `280.35 tok/s` pooled buffered HTTP client-wall vs `133.22 tok/s` plain (`2.104x`), `48/48` ABBA legs bit-identical, `12/12` cross-binary FNV-64 match.
5. **Live stats counters (`splice-stats-final.json`):** `mode: "managed-decode"`, `engine: "strata"`, `spec_decode_active: true`, `acceleration: true`, `requests: 26`, `completion_tokens: 4808`, `decode_tok_s: 300.73`, `spec: {offered: 8240, accepted: 3572, accept_rate: 0.4335}`, `managed: {rounds: 1210, drafted: 1202, verify_rows: 9450}`, `respawn_fails: 0`.
6. **Live positive-temperature `SEND_LOGITS` fallback (`e2e-5step.json` `step6_positive_temp_send_logits`):** On the live managed `B2` server, `POST /v1/completions` with `temperature: 0.7`, `max_tokens: 32` exercised `LSP1_SEND_LOGITS` (`[1,1,248077]` fp16 logits truncated to the `tokenizer.json` unpadded vocabulary matching `GET /vocab`, excluding padded `lm_head` rows `248077..248319`): `seed: 42` replay bit-identical (`seed42_replay_identical: true`), `seed: 42` vs `seed: 99` distinct (`seed42_vs_seed99_distinct: true`), streaming `stream: true` terminated cleanly with `[DONE]` (`32` tokens), `sampled.requests: 4`, `spec.offered` unchanged during sampled calls (`spec_offered_unchanged_during_sampled: true`), and a subsequent greedy `temperature: 0.0` call recovered exact PR #198 FNV-64 parity (`3891037fff8d638c`).

## Verify Widths 2–8 Zero Serial Fallback (`bench-window.log`)

Measured with zero opt-in env vars (`strata-q4-lite --bench-window 1,2,3,4,5,6,7,8 --reps 20`, RAM-locked PLE, 0 drive reads):

| Width `N` | ms / window | Ratio vs plain (`7.008 ms`) | Accepted (20 windows) |
|---:|---:|---:|---:|
| Plain (`1`) | 7.008 | 1.00x | — |
| `2` | 9.024 | 1.29x | 20/20 |
| `3` | 11.054 | 1.58x | 20/20 |
| `4` | 9.617 | 1.37x | 20/20 |
| `5` | 10.183 | 1.45x | 20/20 |
| `6` | 10.890 | 1.55x | 20/20 |
| **`7`** | **11.486** | **1.64x** | **20/20 (graph active)** |
| **`8`** | **11.800** | **1.68x** | **20/20 (graph active)** |

## Coreglass `cuda-xray` Zero-New-Spill Audit (`xray-sm86-summary.txt`)

BEFORE vs AFTER on compiled `sm_86` cubins after applying `strata-rtx3090-e2e-defaults.diff` (755 audited kernels, **0 new spills**):
- `q4_verify_bw` (`201`), `q4_router` (`25`), `q4_gdn` (`25`), `q4_vhead_bw` (`19`): **270/270 hot decode kernels with 0 spills** (unchanged BEFORE -> AFTER).
- `q4_moe` (`455 -> 460`, spills `220 -> 220`): all 5 new `k_s8_rows_tok<R, 1>` prefill kernels compile with **0 spills**.
- `q4_dflash2_bw` (`14`, spills `2 -> 2`): **12/12 active greedy kernels with 0 spills** (2 inactive sampling-only kernels are never invoked in greedy managed decode).
- `q4_engine` (`11`, spills `1 -> 1`): unchanged.

## Artifacts

- `receipt.json`, `rows.json`: ABBA summary and full 60-leg raw token ID arrays (`S0` + 48 ABBA legs).
- `e2e-5step.json`, `stream-12p.json`, `splice-doctor.json`, `splice-stats-*.json`: live 5-step + positive-temperature `SEND_LOGITS` verification and streaming receipts.
- `bench-window.log`, `worker-B1.log`, `worker-B2.log`, `abba-order.txt`, `card.txt`: raw timing, warm RAM-locked PLE proof, and hardware card.
- `xray-sm86-summary.txt`, `strata-rtx3090-e2e-defaults.diff`: BEFORE/AFTER `sm_86` Coreglass `cuda-xray` spill audit and full Strata diff from base `5a08db6123e230a898198923ce5bdb55b9fc3b84`.

## Limits

- Measured on one RTX 3090 24 GB card, one 12-prompt greedy panel (`prompts12.txt`, 192 tokens/prompt), `Qwen4-35B-A3B-Compact.strata` + RAM-locked `PLE-Q8_0.gguf` + Q8_0 DFlash2 drafter (`tree_n=8`).
- Pooled 12-prompt managed decode clears `>= 300 tok/s` (`303.79 tok/s`, `302.21 tok/s` pure post-prefill), whereas pooled 12-prompt HTTP client-wall including prefill stays below `300 tok/s` (`280.35 tok/s` buffered, `272.08 tok/s` unbuffered streaming) because exact lossless prefill + HTTP framing adds `52.9 ms`/prompt mean (`~634 ms` over 12 prompts).
- Requires a host with enough RAM (`>= 32 GiB` free) to lock the 20.3 GiB PLE-Q8 table in memory (`ulimit -l unlimited` or host memlock allowance).
- Sampling (`temperature > 0`) falls back to target-only decode per `splice-core`'s exactness policy: `ls-worker-strata-q4` emits a `[1,1,V]` fp16 logits record when `LSP1_SEND_LOGITS` is set (truncated to the `tokenizer.json` unpadded vocabulary size so it matches `GET /vocab`), without speculation, and resets cleanly back to managed DFlash2 decode on subsequent `temperature == 0` requests.
- SDK-free builds of `ls-worker-strata-q4` (`engine_bind=none`) advertise `cap=verify stub` in `--capabilities` and are rejected by `auto_router.probe_engines()` (`spawnable=False, verify=False`) so `.strata` packs are only routed when the worker is linked against the Q4Lite SDK.
