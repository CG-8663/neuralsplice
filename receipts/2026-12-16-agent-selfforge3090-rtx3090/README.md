# agent SelfForge-35B IQ2_XS 24GB-fit decode ABBA — RTX 3090 (rtx3090-host, 2026-12-16)

Joshua #12615/#12727. Paired interleaved ABBA decode benchmark on the RTX 3090:
**arm A** = stock direct decode via agent's CUDA llama-server
(`scratch/agent-ampere/stock-bin/llama-server`, llama.cpp fb8774a);
**arm B** = NeuralSplice xkv-bridge managed decode (`xkv_llama_tool export` -> state
-> `import` decode, built against the same fb8774a `build/bin` libs). Same model,
same settings (n_ctx 4096, f16 KV, fa on, ngl 99, batch 512, threads 8, greedy).

## Model staging
- `joshuaswarren/SelfForge-35B` `SelfForge-35B-gen3.2-IQ2_XS.gguf` staged at
  `/mnt/qnap-cold/agent-selfforge-3090/`; resumed to full size 23,137,009,024 bytes and
  **sha256-verified against the HF LFS oid**
  `a031a1a9f8d3f484c6a1b892fcf526e01e4b98f09b13b2a9322df23468207f3e`.

## Service safety (Remnic)
- Failover verified live **HTTP 200** at the Remnic failover host's
  `/engram/v1/recall` endpoint (and local 200) **before** pausing; `remnic.service` stopped for the clean window
  (GPU freed to 12 MiB) and restored by an EXIT trap; post-run local and failover
  both 200, unit active.

## Results (48 greedy decode tokens per leg, 409-token prompt, legs A B B A, 2 legs per arm)
The two arms measure **different boundaries**, so their headline numbers are **not a
same-statistic speed ratio** and are reported side by side, not as a win/loss:

| arm | boundary | 2 legs | mean (= median for n=2) |
|---|---|---|---|
| A stock llama-server direct | llama-server `predicted_per_second` (10.2 ms/tok, through the HTTP slot loop) | 97.47, 98.12 tok/s | **97.8 tok/s** |
| B xkv-bridge managed (import decode) | 47 tokens / sum of per-step `step_ms` (includes the one-time step-0) | 91.92, 92.54 tok/s | **92.2 tok/s** |

Note: `result.json`'s legacy `managed_vs_stock_ratio` field is superseded by the
side-by-side boundary table above.

Arm B step breakdown (per leg): step 0 is a one-time **102.8 ms / 89.0 ms**; excluding
step 0 the same legs give **112.6 / 109.8 tok/s**; median step **8.75 ms = 114 tok/s**;
steady steps 4+ average **118.3 / 117.0 tok/s (~8.5 ms/tok)**. So managed steady-state
decode runs at roughly 8.5 ms/tok versus stock's 10.2 ms/tok, with a one-time ~90-100 ms
first-step cost on the managed arm. The import itself (KV replay through the XKV state
round-trip) is untimed in this receipt.

## Parity (programmatic, never hand-diffed; raw legs in `legA1/A2/B1/B2.json`, `export.json`)
- Managed path **LOSSLESS**: B1 == B2 == export token ids 48/48; logit margins bit-exact
  (max abs diff **0.0** across all 47 shift-1-aligned values, because import supplies
  the first token).
- Stock server repeatable (A1 == A2, 48/48); managed repeatable (B1 == B2, 48/48).
- Stock vs managed **diverge at step 0 and produce different continuations**: 48/48
  positions differ (first diff at 0) in both A-vs-B pairs. The step-0 divergence is
  **consistent with a flat step-0 distribution** (managed step-0 top-2 margin 0.0273 in
  `export.json`; stock chosen token 3601 logprob -2.29) — the stock leg logged top-1
  only, so this is not proof of a stock runner-up near-tie; cross-process prefill
  numerics is the plausible mechanism, not a decode-path defect; both arms
  deterministic across their 2 legs.

## Cleanup
- Staged model scratch `/mnt/qnap-cold/agent-selfforge-3090` and `agent-sf3090`
  removed after this receipt was committed; rtx3090-host services verified restored
  (remnic local 200, Remnic failover host 200, qmd GPU resident).
