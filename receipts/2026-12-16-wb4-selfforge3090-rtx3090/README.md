# wB4 SelfForge-35B IQ2_XS 24GB-fit decode ABBA — RTX 3090 (jarvis-ml, 2026-12-16)

Joshua #12615/#12727. Paired interleaved ABBA decode benchmark on the RTX 3090:
**arm A** = stock direct decode via wB4's CUDA llama-server
(`scratch/wFE-ampere.oAkNXPwd/stock-bin/llama-server`, llama.cpp fb8774a);
**arm B** = NeuralSplice xkv-bridge managed decode (`xkv_llama_tool export` -> state
-> `import` decode, built against the same fb8774a `build/bin` libs). Same model,
same settings (n_ctx 4096, f16 KV, fa on, ngl 99, batch 512, threads 8, greedy).

## Model staging
- `joshuaswarren/SelfForge-35B` `SelfForge-35B-gen3.2-IQ2_XS.gguf` staged at
  `/mnt/qnap-cold/wB4-selfforge-3090/`; resumed to full size 23,137,009,024 bytes and
  **sha256-verified against the HF LFS oid**
  `a031a1a9f8d3f484c6a1b892fcf526e01e4b98f09b13b2a9322df23468207f3e`.

## Service safety (Remnic)
- Failover verified live **HTTP 200** at `http://192.168.3.200:4318/engram/v1/recall`
  (and local 200) **before** pausing; `remnic.service` stopped for the clean window
  (GPU freed to 12 MiB) and restored by an EXIT trap; post-run local and failover
  both 200, unit active.

## Results (48 greedy decode tokens per leg, 409-token prompt, legs A B B A)
| arm | legs tok/s | median tok/s |
|---|---|---|
| A stock llama-server direct | 97.47, 98.12 | **97.8** |
| B xkv-bridge managed (import decode) | 91.92, 92.54 | **92.2** |

Managed-vs-stock decode ratio: **0.943** (managed import decode is ~6% slower than
stock direct decode on the same GPU — expected: the import path replays the KV
through the XKV state round-trip; the win of the managed path is disagg, not
same-host decode).

## Parity (programmatic, never hand-diffed; raw legs in `legA1/A2/B1/B2.json`, `export.json`)
- Managed path **LOSSLESS**: export vs import token ids equal 48/48 on both B legs;
  logit margins bit-exact (max abs diff **0.0**, shift-1 aligned because import
  supplies the first token).
- Stock server repeatable (A1 == A2, 48/48); managed repeatable (B1 == B2, 48/48).
- Stock vs managed diverge at **step 0** on a **0.0273-logit near-tie**
  (server picks 3601, managed picks 760) — cross-process prefill numerics, not a
  decode-path defect; both arms deterministic across repeats.

## Cleanup
- Staged model scratch `/mnt/qnap-cold/wB4-selfforge-3090` and `/tmp/wb4-sf3090`
  removed after this receipt was committed; jarvis-ml services verified restored
  (remnic :4318 local 200, failover 192.168.3.200 :4318 200, qmd GPU resident).
