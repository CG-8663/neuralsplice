# Betelgeuse 0.10.1-dev + DFlash2 on the RTX 5060 Ti (sm_120): honest loss, byte-identical

Engine: Betelgeuse-AI/Betelgeuse `bel-server` **0.10.1-dev** (commit `14e996a`,
"release: bump version to 0.10.1 and refresh Qwen4 ordinary docs"), built from
source with `CMAKE_BUILD_TYPE=Release`, `CMAKE_CUDA_ARCHITECTURES=120a`, GNU 16.1.1,
Linux aarch64. Card: NVIDIA GeForce RTX 5060 Ti 16 GB, driver 620.73.04. This is the
sm_120 counterpart to `receipts/2026-12-17-betelgeuse-dflash2-3090`: the upstream
release binary is sm_86-only, so this host needed the source build the 3090 receipt
called out.

Model: `cos401-qwen4-35b-jwcore-r13-Q4_K_M.gguf` (33.5 GB, SHA-256
`b68a8213f5c13f30204eb842e45a801b2b2778998eea6ca7b84fd61b5da572ac`), ctx 8192,
KV f16/f16, `--temp 0`. Drafter: `Qwen4-35B-A3B-DFlash2-MXFP4.gguf` (Sagittarius-A,
221 MB, SHA-256 `98f618f2a6a0483f091bf52c821af20cecca4f6077b85152c9fc5141f96dff68`
— same file as the 3090 receipt).

## Runs

Same harness shape as the 3090 receipt (`eval.sh`): one fixed ~30-token request,
`max_tokens=256`, greedy, via `/v1/completions`; a 48-token warm request ran first
on each server. Raw responses are in `*-run.json` / `*-warm.json`; server logs are
trimmed of `unused tensor` warnings only. Paths are replaced (`$MODELS`, `$HOME`).

| arm | flags | decode tok/s | draft acceptance | output vs plain |
|---|---|---:|---:|---|
| plain | (none) | **37.06** | — | reference |
| spec sequential | `-md DFlash2 --spec-type draft-dflash2 -ngld all -ctkd bf16 -ctvd bf16 --spec-draft-adaptive --spec-verify sequential` | **34.75** (0.94x) | 177/231 = 76.6%, mean len 3.30 | **byte-identical** (1077 chars both) |

Timings are llama.cpp `timings.predicted_per_second` over the 256 generated tokens;
prompt eval was ~12.8 tok/s in both arms (4-token uncached remainder after slot
reuse of the cached prefix).

## Reading

This is a measured loss, kept on purpose. Note on the comparison baseline: the
3090's 2.69x single-prompt figure did not survive a 12-prompt ABBA panel in the
same CPU-expert regime (matched median 0.87x — see
`receipts/2026-12-17-betelgeuse-dflash2-3090-panel/`); the earlier number was a
cold-vs-warm artifact, so CPU-expert offload alone does not make DFlash2 pay.
Here the 33.5 GB Q4_K_M target also exceeds the 16 GB card — the server
logs `tensor overrides to CPU are used with mmap` (partial offload) — yet
draft+verify still costs more than it returns at single-slot decode on sm_120.
Acceptance was high (76.6%), so the loss is in the verify path cost, not draft
quality. `--spec-verify batched` was not run on this card; the
3090 receipt shows batched diverges, so sequential is the only parity-safe arm.

Do not quote this row as a speedup. It bounds where Betelgeuse+DFlash2 pays:
byte-identical output, slower decode, on this model/quant/card combination.
