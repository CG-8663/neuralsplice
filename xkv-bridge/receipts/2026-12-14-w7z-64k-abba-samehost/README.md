# XKV-Bridge 64K same-host ABBA proof (2026-12-14, w7Z)

Closes the last open cell of `2026-12-14-w7p-real-pair-qualification.md`:
the 64K row was "remote-only, `tokens_equal` unmeasurable — decode-side BO
limit is Asahi-side." This run produces the matched cold-vs-handoff ABBA
pairs and the exact token parity audit at 65536 tokens.

## Pair and identity

- Host: jw16-linux — 16-inch M1 Max on Asahi Linux
  (`7.3.0-6-2-egpu-ARCH`), RTX 5060 Ti 16 GB eGPU (driver 620.73.04, sm120).
- Remote: llama.cpp CUDA prefill (`xkv_llama_tool_cuda`, llama.cpp
  `fb8774a79f7138415cb6d48d5fc85c632bfcdc0f`) -> XKV f16 over loopback ->
  mlx-omarchy Vulkan decode on the Apple iGPU (mlx-lm 0.32.2).
- Local: same mlx-omarchy model, fresh prompt cache, chunked prefill +
  greedy decode — no bridge.
- Model: Qwen3-0.6B bf16 matched pair, content hash
  `6d04e0dd8a34af813c0c3e461f3cfce6d34e5919c40fad771356ac6227a6543c`
  (HF snapshot `c1899de`).
- Prompt: 65536 tokens (`u32` file), 24 greedy decode tokens per leg.
- Prefill node env: `XKV_NCTX=66560 XKV_NUBATCH=1024 XKV_NGL=99
  XKV_THREADS=8 GGML_CUDA_NO_PINNED=1` — 9298 MiB VRAM resident
  (the NO_PINNED path; `cudaHostRegister` of the KV span is skipped).
- KV payload: ~7.5 GB over loopback per fetch (28 layers, 8 KV heads,
  128 head_dim, f16 K+V).

## The decode-side BO fix (why this is now measurable)

The earlier local 64K run died at
`vkAllocateMemory: VK_ERROR_OUT_OF_DEVICE_MEMORY
(request=4026531840 bytes)` — a single ~3.75 GiB transient inside the
2048-token prefill chunk exceeds the Asahi driver's ~4 GiB USC window.
The local legs here ran `LOCAL_STEP=512`: chunked prefill is numerically
identical (same KV state, same logits — only the per-submit slice
changes), so the parity gate is not weakened. Remote decode is
unaffected: imported KV lands as per-layer arrays and decodes 1 token at
a time.

## ABBA result (R, L, L, R)

| Leg | Side | Total s | Ties |
|-----|------|---------|------|
| 0   | R    | 47.544  | []   |
| 1   | L    | 338.082 | []   |
| 2   | L    | 341.710 | []   |
| 3   | R    | 47.416  | []   |

- **Speedup: 7.1–7.2x** (local/remote per pair: 7.11x, 7.21x; mean
  339.9 / 47.5 = 7.16x). Trend holds: 4.4x @16K, 6.0x @48K, ~7.2x @64K —
  mlx-local prefill scales ~quadratic on this card while the bridge cost
  is dominated by the CUDA prefill + 7.5 GB export.
- **Exact parity: all 4 remote×local pairs `tokens_equal=true`,
  `n_diff=0`** — byte-identical token IDs, both remote legs against both
  local legs.
- **Zero 0.0 ties**: per-token top-5 logits captured on both decode
  paths; `margin <= 0.0` never occurs. min top1-top2 margin: remote
  0.336, local 0.32 — every margin also clears the 0.25 fragile-position
  epsilon. The 48K tie-flip (one 0.0 margin at decode index 4) does not
  reproduce at 64K.

## Artifacts

- `RESULT-64k-abba.json` — full structured result: per-leg token IDs,
  margins, top-5 (ids, logits) per generated token, per-pair divergence
  records, totals.
- `run.log` / `run.err` — raw harness stdout/stderr.
- Harness: `tools/xkv_abba_diffcheck.py` (env `LEGS=RLLR LOCAL_STEP=512
  N_GEN=24 PROMPT=/tmp/w7p-prompt64k.u32`), ran under
  `~/venvs/w70-bey05/bin/python` on jw16; scratch copy at
  `jw16:~/scratch/wAX-xkv/w7z-64k-diffcheck.py`.
- Prefill server: `jw16:~/scratch/wAX-xkv/run-serve64k.sh`
  (wAX-serve.py + `LD_LIBRARY_PATH=/home/joshuawarren/src/llama.cpp/
  build-cuda-wfp/bin`; the earlier `llama-cpp-ergo/build-sm120` path no
  longer exists — the same pinned build at `fb8774a`).

## Read

The xkv bridge is lossless and ~7.2x faster than local prefill at the
full 64K context on a consumer 16 GB card — the largest matched pair yet,
and the first 64K `tokens_equal` measurement anywhere in the series.
Export still dominates remote time; wire is ~1 s of it same-host.
Single prompt, single model, single card — a frontier qualification
receipt, consistent with the 16K/48K rows beside it.
