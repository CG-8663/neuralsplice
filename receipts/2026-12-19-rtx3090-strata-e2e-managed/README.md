# RTX 3090: NeuralSplice Managed Decode End-to-End with Strata Q4Lite + DFlash2 (`>= 300 tok/s`, Lossless)

Date: 2026-12-19. GPU: NVIDIA GeForce RTX 3090 24 GB (`sm_86`, 82 SMs, 6 MiB L2, driver `595.112.07`, CUDA 13.2, 350 W TDP; see `card.txt`).

## What This Measures

Full end-to-end NeuralSplice managed decode on one RTX 3090 serving `Qwen4-35B-A3B-Compact.strata` (`100.0%` of 10,240 routed experts resident in 8.00 GiB VRAM, 0 drive reads) + warm RAM-locked `Qwen4-35B-A3B-PLE-Q8_0.gguf` (`20.27 GiB` locked and pre-faulted in RAM before readiness, zero cold-paging illusion) + in-worker Q8_0 DFlash2 drafter (`qwen4-dflash2-q8-clean.pack`, `tree_n=8`, `draft_conf=0.95`, 0 MiB extra head VRAM via resident bit-plane `vhead_bp`).

The server launches via the default zero-flag path with **zero opt-in environment variables** (`STRATA_NV_Q4`, `STRATA_BW_Q4`, `STRATA_BW_Q4_EXACT`, `STRATA_BW_Q4_FAST` explicitly unset):

```bash
splice up Qwen4-35B-A3B-Compact.strata --port 18192
```

This starts `splice-core serve --managed-decode --engine strata --spec-k 7 --metacontroller off`, `ls-worker-strata-q4` over LSP1 shared memory (`LSP1_MANAGED` / `LSP1_MANAGED_DONE` / `LSP1_MANAGED_STATS` with inline UTF-8 pieces), and `layersplice.strata_tokenizer_srv`.

## Matched Interleaved ABBA Result (Live HTTP Front Door)

Warmup leg `S0` (discarded) followed by matched interleaved `A1, B1, B2, A2` over all 12 prompts in `prompts12.txt` × 192 greedy tokens (`temperature: 0.0`, `POST /v1/completions` through `splice-core` on `:18192`, identical 1-call 8-token prefill warmup per server start).

- **Arm A (Plain direct):** `splice-core serve --engine strata --metacontroller off` (no `--managed-decode`, `mode: "managed-plain"`, `spec_decode_active: false`) + `ls-worker-strata-q4 --no-draft` over LSP1 SHM.
- **Arm B (NeuralSplice Managed Decode):** default `splice up Qwen4-35B-A3B-Compact.strata --port 18192` (`mode: "managed-decode"`, `spec_decode_active: true`, `--spec-k 7`, zero env vars).

| Leg | Arm | Parity vs `A1` | Cross-Binary FNV-64 | Decode (tok/s) | Pure Post-Prefill Decode (tok/s) | Total HTTP Client-Wall (tok/s) | Tok/rd | Mean ms/rd |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `S0` | Managed warmup (discarded) | 12/12 | 12/12 | 307.23 | 305.63 | 280.11 | 3.898 | 12.75 |
| `A1` | Plain direct (`A`) | 12/12 | 12/12 | 139.64 | 138.91 | 133.71 | 1.000 | — |
| `B1` | Managed decode (`B`) | 12/12 | 12/12 | **305.46** | **303.87** | **277.34** | 3.898 | 12.83 |
| `B2` | Managed decode (`B`) | 12/12 | 12/12 | **302.76** | **301.19** | **275.94** | 3.898 | 12.94 |
| `A2` | Plain direct (`A`) | 12/12 | 12/12 | 137.84 | 137.12 | 132.08 | 1.000 | — |

- **Pooled Plain (`A1+A2`):** `138.73 tok/s` decode (`138.01` pure 191-token post-prefill decode; `132.89 tok/s` total HTTP client-wall including prefill + JSON).
- **Pooled NeuralSplice Managed Decode (`B1+B2`):** **`304.11 tok/s` decode** (**`302.52 tok/s`** pure 191-token post-prefill decode; **`276.64 tok/s`** total buffered HTTP client-wall including prefill + JSON; **`280.07 tok/s`** total streaming HTTP client-wall across the 12 prompts).
- **Speedup (`B / A`):** **`2.192x`** decode (`2.082x` total HTTP client-wall including prefill).
- **Peak prompt:** `p03` at **`448.69 tok/s`** decode (`3.249x` plain) and **`393.76 tok/s`** total HTTP client-wall.
- **Lossless parity:** **`48/48` ABBA legs bit-identical** (`A1 == B1 == B2 == A2`, 9,216/9,216 raw token IDs in `rows.json`) and **`12/12` cross-binary FNV-64 exact match** against the standalone `strata-q4-lite` Round 5 ground-truth hashes.

## Per-Prompt Breakdown (`B1+B2` vs `A1+A2`)

| Prompt | Input tok | FNV-64 (`A1 == B1 == B2 == A2`) | Plain Decode (tok/s) | Managed Decode (tok/s) | Speedup | Managed HTTP Wall (tok/s) | Prefill+HTTP (ms) |
|---|---:|---|---:|---:|---:|---:|---:|
| `p00` | 74 | `3891037fff8d638c` | 139.62 | 391.65 | 2.805x | 346.46 | 63.9 |
| `p01` | 116 | `6be71a5b1735b70a` | 138.55 | 326.39 | 2.356x | 291.81 | 69.7 |
| `p02` | 67 | `2311e71cd3dd198f` | 139.08 | 260.14 | 1.870x | 241.12 | 58.2 |
| `p03` | 79 | `71efa5cca0eeeb53` | 138.12 | **448.69** | **3.249x** | **393.76** | 59.7 |
| `p04` | 71 | `d76286650adac7de` | 139.13 | 277.84 | 1.997x | 253.97 | 64.9 |
| `p05` | 77 | `e46302adb3ef8115` | 139.39 | 440.26 | 3.159x | 388.93 | 57.6 |
| `p06` | 94 | `808691adc75b8df6` | 138.66 | 441.26 | 3.182x | 387.86 | 59.9 |
| `p07` | 96 | `fc6572aef748b273` | 137.28 | 303.87 | 2.214x | 275.81 | 64.3 |
| `p08` | 111 | `55ca1671a33dc189` | 138.58 | 289.33 | 2.088x | 263.20 | 65.9 |
| `p09` | 43 | `aee499a8aa7c0bd9` | 138.25 | 205.33 | 1.485x | 192.97 | 59.9 |
| `p10` | 49 | `776ceaf634d7f1fe` | 138.94 | 224.06 | 1.613x | 207.88 | 66.7 |
| `p11` | 44 | `9e24ab1def8de463` | 139.21 | 281.47 | 2.022x | 258.21 | 61.4 |

## 5-Step Live Managed Verification (`e2e-5step.json`)

1. **Zero-env launch & warm RAM-locked PLE (`worker-B1.log`):** `splice up Qwen4-35B-A3B-Compact.strata --port 18192` booted with `bw=1 exact=1`, `experts 10240 VRAM (8.00 GiB), 0 host`, `PLE table locked+faulted in RAM (20.27 GiB)`, `tree_n=8, draft_conf=0.95, win7=1, win8=1`, and ready in `37.2 s` (`B1`) / `24.1 s` (`B2`).
2. **Health & `splice doctor` (`splice-doctor.json`):** `splice doctor --url http://127.0.0.1:18192` exited `0` with `{"ready": true, "model": "Qwen4-35B-A3B-Compact"}`; `GET /health` returned `{"status": "ok", "mode": "managed-decode", "engine": "strata", "respawn_fails": 0}`.
3. **Live streaming (`stream-12p.json`):**
   - 12-prompt streaming `POST /v1/completions` (`stream: true`): `280.07 tok/s` pooled client-wall (including prefill), `12/12` terminal `[DONE]`. Median prefill+HTTP overhead on buffered calls is `62.6 ms` (`57.6–69.7 ms`); Python `http.client` SSE first-content-chunk latency was `211.3 ms` median (client-side read buffering).
   - Live streaming `POST /v1/chat/completions` (`stream: true`, OpenAI `messages` tokenized by `strata_tokenizer_srv`): `192` tokens, `192` SSE chunks, `362.41 tok/s` client-wall, `done: true`, coherent UTF-8 output.
4. **Matched ABBA & parity (`receipt.json`, `rows.json`):** `304.11 tok/s` decode vs `138.73 tok/s` plain (`2.192x`), `48/48` ABBA legs bit-identical, `12/12` cross-binary FNV-64 match.
5. **Live stats counters (`splice-stats-final.json`):** `mode: "managed-decode"`, `engine: "strata"`, `spec_decode_active: true`, `acceleration: true`, `requests: 26`, `completion_tokens: 4808`, `decode_tok_s: 309.19`, `spec: {offered: 8226, accepted: 3574, accept_rate: 0.4345}`, `managed: {rounds: 1208, drafted: 1200, verify_rows: 9434}`, `respawn_fails: 0`.

## Verify Widths 2–8 Zero Serial Fallback (`bench-window.log`)

Measured with zero opt-in env vars (`strata-q4-lite --bench-window 1,2,3,4,5,6,7,8 --reps 20`, RAM-locked PLE, 0 drive reads):

| Width `N` | ms / window | Ratio vs plain (`7.082 ms`) | Accepted (20 windows) |
|---:|---:|---:|---:|
| Plain (`1`) | 7.082 | 1.00x | — |
| `2` | 9.063 | 1.28x | 20/20 |
| `3` | 11.144 | 1.57x | 20/20 |
| `4` | 9.665 | 1.36x | 20/20 |
| `5` | 10.673 | 1.51x | 20/20 |
| `6` | 11.247 | 1.59x | 20/20 |
| **`7`** | **11.806** | **1.67x** | **20/20 (graph active)** |
| **`8`** | **11.740** | **1.66x** | **20/20 (graph active)** |

## Coreglass `cuda-xray` Zero-Spill Check (`xray-sm86-summary.txt`)

Verified on compiled `sm_86` cubins after applying `strata-rtx3090-e2e-defaults.diff`:
- `q4_verify_bw` (201), `q4_router` (25), `q4_gdn` (25), `q4_vhead_bw` (19): **270/270 kernels with 0 spills**.
- `q4_dflash2_bw` (14): **12/12 active greedy kernels with 0 spills** (2 inactive sampling-only kernels are never invoked in greedy managed decode).

## Artifacts

- `receipt.json`, `rows.json`: ABBA summary and full 60-leg raw token ID arrays (`S0` + 48 ABBA legs).
- `e2e-5step.json`, `stream-12p.json`, `splice-doctor.json`, `splice-stats-*.json`: live 5-step verification and streaming receipts.
- `bench-window.log`, `worker-B1.log`, `worker-B2.log`, `abba-order.txt`, `card.txt`: raw timing, warm RAM-locked PLE proof, and hardware card.
- `xray-sm86-summary.txt`, `strata-rtx3090-e2e-defaults.diff`: `sm_86` zero-spill check and Strata default-ON / per-round API diff (base `5a08db6123e230a898198923ce5bdb55b9fc3b84`).

## Limits

- Measured on one RTX 3090 24 GB card, one 12-prompt greedy panel (`prompts12.txt`, 192 tokens/prompt), `Qwen4-35B-A3B-Compact.strata` + RAM-locked `PLE-Q8_0.gguf` + Q8_0 DFlash2 drafter (`tree_n=8`).
- Requires a host with enough RAM (`>= 32 GiB` free) to lock the 20.3 GiB PLE-Q8 table in memory (`ulimit -l unlimited` or host memlock allowance).
- Sampling (`temperature > 0`) falls back to target-only decode per `splice-core`'s exactness policy.
