# Betelgeuse 0.10.0 + Sagittarius-A DFlash2 on the RTX 3090: Qwen4-35B-A3B GSQ-RCO IQ3_XXS

> **INVALIDATED (2026-12-17).** The 2.69x sequential-verify figure below is a
> cold-paging artifact, not a result: the plain-decode arm ran unwarmed
> (38.18 tok/s) against a warmed speculation arm. A warmed rerun measured
> plain at 119.50 tok/s and DFlash2 at 109.37 tok/s — a loss, not a speedup.
> The comparison was not an interleaved warmed ABBA. This receipt is kept for
> provenance only; no paper table, README row, or doc may cite its speedup.
> A second 12-prompt position-controlled panel in the same regime,
> `receipts/2026-12-17-betelgeuse-dflash2-3090-panel/`, measured a **0.87x**
> ratio of decode medians (88.58 vs 102.21 tok/s), byte-identical on 12/12
> prompts: the token-exactness finding stands, the speed claim does not.

Engine: Betelgeuse-AI/Betelgeuse `bel-server` **0.10.0** (commit `c4a4d2fb0e77171046e83e90717ae90d179ae30a`,
CUDA 13 backend, `supported_gpu_architectures: ["sm_86"]` per `build-info.json`). Card: RTX 3090 24 GB,
driver 595.xx line, CUDA 13 runtime. Model: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` two-part GGUF
(37.4 GB total; shard SHA-256 `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033` and
`537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`). Drafter:
`Qwen4-35B-A3B-DFlash2-MXFP4.gguf` (Sagittarius-A, 221 MB, SHA-256
`98f618f2a6a0483f091bf52c821af20cecca4f6077b85152c9fc5141f96dff68`).

Because the target is ~1.6x the card's VRAM, `--fit` placed most expert weights in host RAM; KV stayed
f16/f16, ctx 8192, `--temp 0`, one slot in use. This is the CPU-expert regime, not the fully-resident one
upstream benchmarks emphasize.

## Runs

Prompt: a fixed ~25-token request to write a small Python HTTP server module; `max_tokens=256`,
greedy, via `/v1/completions`. A 48-token warm request ran first on each server. Raw responses are in
`*-run.json` / `*-warm.json`; server logs are trimmed of `unused tensor` warnings only. Paths are
replaced (`$MODELS`).

| arm | flags | decode tok/s | draft acceptance | output vs plain |
|---|---|---:|---:|---|
| plain | (none) | **38.18** | — | reference |
| spec batched | `-md DFlash2 --spec-type draft-dflash2 -ngld all -ctkd bf16 -ctvd bf16 --spec-draft-adaptive --spec-verify batched` | **65.44** (1.71x) | 175/239 = 73.2%, mean len 3.19 | **diverges** at char 81 |
| spec sequential | same but `--spec-verify sequential` | **102.71** (2.69x) | 169/258 = 65.5%, mean len ~2.6-3.2 | **byte-identical** (1053 chars both) |

Timings are llama.cpp `timings.predicted_per_second` over the 256 generated tokens; prompt eval was
~47-50 tok/s in all arms (4-token uncached remainder after slot reuse of the cached prefix).

## Findings

- **Sequential greedy verification produced byte-identical text** to Betelgeuse plain decode on this prompt
  (1053/1053 chars identical). The responses do not include token IDs. This matches upstream's caveat that `--spec-verify batched`
  is experimental and *not* bitwise: the batched arm diverged at character 81
  (`Run with: python` vs `Run with:  python`) despite 73% draft acceptance.
- **Batched verify is faster per round but loses parity** (65.4 vs 102.7 tok/s here — sequential won
  outright at this acceptance rate and batch shape). Do not ship batched verify where token parity
  matters.
- **2.69x decode** on a CPU-expert-resident 35B-A3B MoE is the headline for the multi-x decode target;
  it is a different memory regime than the fully-resident numbers upstream publishes, so it is not
  directly comparable to their ~72 tok/s ordinary figure (which also used a different quant class).
- Parity vs stock llama.cpp/Strata on the same GGUF was **not** measured in this window; Betelgeuse is
  a llama.cpp fork, and the sequential arm's bitwise match is against Betelgeuse plain, not upstream.

## Not measured / limits

- One prompt, one run per arm, ~8-minute window inside a service-restart envelope. No ABBA, no
  variance estimate. Decode tok/s on a CPU-bound expert regime is sensitive to host load
  (load average was ~7-15 during the window from unrelated jobs).
- BasinKV (`-ctk/-ctv nvfp4 --kv-host-mib`) and the unified VMM expert bank (`--moe-cache-mib`,
  1000 permanent + 327 dynamic slots) were **not** exercised; they target the Qwen4 QSA/GSQ long-context
  path and need a dedicated window.
- The release binary is `sm_86` only. The RTX 5060 Ti (Blackwell, `sm_120`) cannot run it; that host
  needs a source build with `CMAKE_CUDA_ARCHITECTURES=120`.
- `strata-ple` GGUFs (e.g. PLE-Q4) do not load: `unknown model architecture: 'strata-ple'`. Betelgeuse
  needs a standard-architecture Qwen4 GGUF.
