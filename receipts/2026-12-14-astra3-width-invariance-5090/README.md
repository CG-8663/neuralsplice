# ASTRA Mechanism #3 (agent) — GPU width-invariance falsifier, RTX 5090

Verdict: **the managed `fb8774a` + #239 + after239 llama.cpp CUDA build is NOT
batch-invariant.** Greedy per-row token IDs diverge between serial (`--parallel 1`)
and concurrent (`--parallel 2` and `--parallel 4`) execution on both shared-root
and fully distinct prompts, including position-0 (prefill) divergence, and
`-ub 1` does not restore exactness. No engine-level batch-invariance knob exists
in this tree (`flash_attn_type` toggles FA only; speculative paths are
`NEURAL_REFLEX`-gated and were not exercised).

## Stack

- llama.cpp source: upstream tarball `fb8774a79f7138415cb6d48d5fc85c632bfcdc0f`
  + `llama-cuda-verify.patch` + `llama-ls-partial.patch` (PR #239) + `after239.diff`;
  applied clean (`PATCHES-OK`). NEURAL_REFLEX unset → after239 is inert.
- Binary: `llama-server` sha256 `922cf48e…e12b2` (cmake Ninja, `-DGGML_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES=120`, nvcc 13.3, driver 580.159.03, RTX 5090 sm_120).
- Model: `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ3_XXS 2-shard; sha256
  `baf836c6…f9f30` / `419b9385…2b808` (~24.5 GiB).
- Driver: `matrix.py` (committed). Greedy `temperature=0`, `n_predict=64`,
  `cache_prompt=false`, `return_tokens=true`; full-ID compare per agent
  full-ID-veto protocol. Reference = serial `--parallel 1`.

## Results (first-divergence token position vs serial; `None` = identical)

| workload              | B=2                | B=4                |
|-----------------------|--------------------|--------------------|
| shared-root siblings  | `[43, 45, 8, -]`   | `[40, -, 19, -]`   |
| distinct prompts      | `[7, 19, 13, 20]`  | `[7, 19, 15, 20]`  |
| `-ub 1` (B=4)         | `[19, 0, 40, -]` shared | `[7, 19, 13, 20]` distinct |

- Same-width rerun (B=4, second pass vs first): `[40, 42, 7, -]` — reruns
  diverge *differently* under arrival jitter; fixed-shape padding alone does
  not pin order.
- Position-0 flip under `-ub 1` on a shared-root row: prefill itself is
  batch-divergent on this build, matching the CPU falsifier result on
  llama-fork `97523346a` (serial-vs-`--parallel 4` greedy token-ID run).
- Timing note: independent-suffix batching is *not* free of correctness cost
  here — lossless use requires either an engine-level pinned/padded executor
  (Detent/CoRun direction) or margin-triggered verify + prefix-state repair
  (MarginGate; margins measured 0.021–0.394 at flip points on the CPU run).

## Files

- `width-invariance.json` — full token arrays + texts per run (sha `be5ed0e0`)
- `astra3-matrix.log` — matrix summary stdout
- `matrix.py` — driver (sha `2e98a429`)
- `sha.txt`, `astra3-run.log` — build/model hashes + setup log

## Window + spend

CloudRift `rtx59-7-48-750-xam.1` (RTX 5090, 31 GiB, 89¢/hr) — id `339185c8`,
~21 min ≈ $0.31; plus two short provisioning attempts (~13 min combined ≈
$0.17) after `instance_name`/key-injection API rejects. All owned instances
`Inactive` + `resources_released=True`. One unrelated team instance
(`1f99b736`, created 09:24 under this key — a rent returned by the API but not
terminable by ById and not present in my holds/billing view) remained Active at
pull time; flagged to Main.

Author-Model: devin/swe-2-high
