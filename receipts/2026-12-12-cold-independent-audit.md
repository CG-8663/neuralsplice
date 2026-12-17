# Independent Technical Audit: Splice (`heterogeneous-composer` @ `origin/main` `6a1777d`)

**Date:** 2026-12-12 07:32 CST  
**Reviewer:** Cold zero-context independent session (`58e5005c-ec51-4cf1-96aa-bc37677998c0`, zero prior context about Joshua, Main, or fleet history)  
**Constraint:** Hard public embargo `#11141` intact — private archive ONLY.

## Verdict
**Promising with major gaps — NOT a press-worthy breakthrough today, and dangerously overclaimed if launched as-is.**  
One genuinely novel, impressive systems result exists in the repo (`xkv-bridge` cross-engine CUDA `llama.cpp` -> Linux MLX prefill/decode disaggregation on hybrid GDN/attention models, delivering 20–33x TTFT reduction and enabling 16K prefill where local MLX OOMs), backed by solid C99 SHM plumbing (`lsp1.h`) and real TLA+ verification. However, the flagship narrative around **cross-engine speculative decoding**, the **"Metacontroller Head"**, the **"17-engine" composable runtime**, and the **zero-flag `splice serve` OpenAI door** collapses under scrutiny: real-prose spec-decode runs are mostly **slower than standalone baselines (`0.34x–1.07x`)**, the metacontroller has **zero live LLM runs** (100% synthetic `sleepUs()` mocks), the `splice-core` HTTP server has a **severe cross-request KV-cache contamination bug** proven in its own soak receipt, and the llama.cpp-family split patches **only support Qwen3**.

## 1. What Genuinely Impresses & Holds Up Under Live Test
1. **`xkv-bridge/` cross-engine, cross-vendor KV + recurrent-state disaggregation (most novel piece):**
   - Bridges CUDA `llama.cpp` prefill -> Linux `omarchy-mlx` decode across hybrid attention + GDN layers, including un-rotating `llama.cpp`'s Hadamard-rotated `q8_0` KV on the receiving GPU.
   - Qwen3.5-9B 16K prompt ready in **6.77 s vs 223.95 s local (33x faster)**, **27/27 token-exact**.
   - Qwen3.8-27B **20x faster at 1K, 29x at 4K**, succeeds at **16K (20.52 s)** where local MLX OOMs.
   - Live local unit suite: **132 passed, 1 skipped**.
2. **Frozen C99 SPSC Shared-Memory Mailbox (`layer-splice/native/lsp1.{h,c}`, `ABI.md`):**
   - Compiles `-O2 -Wall -Wextra -std=c99` with zero warnings; `lsp1_echo selftest 1000 2560` **PASS: best RTT 2.98 us, avg RTT 3.81 us**; Python ctypes `5.67 us` / `6.30 us` one-way median; ARM64 torn-read stress test PASS.
3. **Formal Verification & Hygiene Gates:**
   - `pytest tools formal`: **42 passed**, live TLA+ TLC on `SpecFabricRollback.tla` catches all 3 injected bugs.
   - Sub-package unit suites: `composer` 274 passed, `spec-fabric` 98 passed, `layer-splice` 95 passed, unified smoke 13/13 OK.

## 2. Six Kill-Shots Caught Under Hostile Audit
1. **Smoking-gun cross-request KV-cache contamination (`door.zig` + `splice_cli.py`):**
   - `door.zig` sets `end_last = false` and never resets/trims worker KV cache between requests (`agent-door-sse-soak.json` line 123: Request #8 literally answers about Requests 0–7!).
   - No EOS stopping (`finish_reason: "length"` hardcoded everywhere); ignores `temperature`, `stop`, `n`; batch-size-1 mutex; per-token non-keep-alive HTTP POST `/detokenize`; spawns a second full CPU `llama-server` just to tokenize; `splice_cli.py:213/263` `tok_port = -1` truthy crash bug!
2. **Headline `2.2x–3.5x` specsplit wins were synthetic 3-token loops:**
   - `sp19w.json` (14B `2.2x`): 4 unique tokens out of 32 (`prompt_file: null`).
   - `sp23.json` (32B `3.0x`): 3 unique tokens out of 32 (`[198, 220, 259, ...]`).
   - Real prose: `spnat.json` `1.07x` (`9.99 vs 9.33`), `spnmd.json` `0.69x` (31% slower), 2-host prose `0.86x` / `0.35x` + divergence at token 62; all live `spec-fabric` runs `<1x`.
3. **Metacontroller Head is 100% synthetic + Watchdog is dead code:**
   - Every number in `agy-metacontroller-ab.json` (`1.55x`, `1.26x`, Pillar D `"PROMOTED"`) comes strictly from `MockWorkerCtx` with `sleepUs()` — zero real LLM runs!
   - When `--metacontroller on` (default), `door.zig:294` routes to `runSteeredSpecPipeline()` which **never calls `hooks.watch`** (coherence watchdog is completely bypassed!) and `consumeStepWithTap()` ignores `hooks.deadline_us` (`ch.wait(600.0)`). `EarlyExitGate`/`KvBudgetPolicy`/`.escalate_precision`/`.adjust_sampling` have zero callers outside unit tests.
4. **`xkv-bridge` not yet proven end-to-end faster than standalone Spark:**
   - `20–33x` TTFT compares Spark prefill vs M1 Max Vulkan prefill (mismatched quants); on 4B `single:spark` beat every split. The real heterogeneous win (Spark CUDA prefill -> **Mac Studio 800 GB/s** decode beating BOTH standalone machines on total wall-clock at 8K–32K real prompts) is projected only.
5. **"17 Engines" is brittle & Qwen3-only:**
   - All 4 llama.cpp-family patches only patch `qwen3.cpp`; 13/18 coverage rows are static regex checks; `vLLM`/`SGLang`/`emmy` only tested 12 tokens on 0.6B.
6. **Split-brain CLI & hardcoded personal lab paths:**
   - Both `composer/pyproject.toml` and `layer-splice/pyproject.toml` install colliding `splice` console scripts; top-level `README.md` omits `layer-splice/`; `adapters.py` hardcodes `/home/<redacted>/...`.

## 3. Ranked Launch-Blocking Fix Checklist (P0/P1)
1. **P0 Correctness (`door.zig` / `driver.zig` / `splice_cli.py`):** Explicit `LSP1_RESET` KV-reset between requests + multi-request independence regression test; real EOS stopping & `finish_reason`; honor or HTTP-400 reject sampling params; fix `tok_port = -1` crash; wire `hooks.watch` + `deadline_us` into `runSteeredSpecPipeline()`; kill per-token non-keep-alive HTTP `/detokenize`.
2. **P0 Scientific Proof (ONE undeniable real-prompt heterogeneous speedup):**
   - Run **live end-to-end** Spark GB10 CUDA prefill -> 100GbE -> **Mac Studio M1 Ultra (800 GB/s)** decode on real 27B–70B+ models at 8K–32K real prompts (matched precision), beating BOTH standalone Spark AND standalone Mac Studio on total request wall-clock!
   - Deliver real `>=1.5x` lossless spec-decode on natural prose/code (HumanEval, GSM8K, ShareGPT — ZERO synthetic loops!) vs fastest single-engine baseline (including `llama.cpp --model-draft`).
3. **P0 Metacontroller Credibility:** Run matched ABBA on **LIVE LLMs** across mixed domains (code + JSON + prose + math) comparing Monolith vs Static-K vs Heuristic vs trained SPLM (held-out split) — or cut unverified ML/bandit claims.
4. **P1 Product Polish:** Unify single `splice` CLI & top-level `README.md`, strip hardcoded `/home/<redacted>/...` paths.
5. **P1 Real Model-Family & Tier-1 Engine Honesty:** Generalize `llama.cpp` split beyond `qwen3.cpp` (Llama-3, Qwen2.5, Qwen3-MoE, Gemma, DeepSeek); ship 3–4 rock-solid Tier-1 engines with live CI and label experimental adapters honestly.
6. **P1 Apples-to-Apples Baselines:** Benchmark head-to-head against `llama.cpp --model-draft`, `llama.cpp` RPC, `oMLX`, and `vLLM` on identical models, quants, and prompts.
