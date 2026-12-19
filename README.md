# NeuralSplice

**Managed decode and KV transfer across local engines, with greedy token
parity as the gate.** Neural Reflex chooses draft depth on the CPU.
`xkv-bridge` translates cache state between engines. [Read the paper (PDF)](paper/neuralsplice.pdf).

On an RTX 3090, **Strata Q4Lite supplies the speedup** through in-worker
DFlash2 and CUDA Graphs. [Standalone `strata-q4-lite`](receipts/2026-12-19-rtx3090-qwen4-300tps-r5/README.md)
reached 309.89 tok/s. [NeuralSplice managed decode](receipts/2026-12-19-rtx3090-strata-e2e-managed/README.md)
reached **303.79 tok/s**, about 2% below that separate CLI run, with
OpenAI streaming, parity counters and `--metacontroller off`. **2.20x**
compares against the same worker without drafts (138.27 tok/s), not the CLI.
The run locked 20.3 GiB of PLE-Q8 in host RAM. Buffered HTTP including
prefill reached 280.35 tok/s; live streaming reached 272.08 tok/s.

Speculation here targets greedy requests (`temperature=0`). With positive
temperature, the Strata worker uses target-only `SEND_LOGITS` sampling.

**It measures the machine it lands on.** On the first `splice serve`, before
the model loads, host profiling measures the machine: the chip (Apple M1 through
M6, base to Ultra), which accelerators it has (ANE, NPU, GPU), sustained RAM
read bandwidth, storage sequential and random read speed, and the live power
mode (macOS Low Power Mode; Linux power profile, with a discharging battery
counting as low power). Those numbers set where the KV cache spills from RAM
to SSD: a fast SSD admits the spill earlier, a slow one is held back until
pressure forces it, and on battery it is deferred because the I/O costs energy.
Nothing is estimated. A quantity that cannot be measured is reported as
unmeasured, and an unmeasured host is priced exactly as an unprofiled one.
The profile is cached under the state dir and reused on every later launch;
`--no-persist-state` or `SPLICE_NO_PERSIST=1` skips it, `--host-profile PATH`
supplies your own, and a dry run never measures. If the power mode changes
while serving (a laptop unplugged), the door re-reads the profile in place,
without a restart or a dropped request. To tune policy configs for one model
against real tok/s, TTFT and lossless parity, see `splice engines tune`.

**Not another inference engine.** NeuralSplice serves one OpenAI port,
`:18092`, in two modes. `splice up MODEL.gguf` (or `MODEL.strata`) runs the decode loop itself
(managed decode): the target checks every draft. Without a model,
discovery can select an eligible local GGUF or fall back to routing.
The `http-proxy` route forwards unchanged: no drafts, no speedup.

```
splice up MODEL.{gguf,strata}   your app ──> NeuralSplice :18092 ──drafts + checks──> llama.cpp / Strata worker
                                           └── live counters: GET /v1/splice/stats
http-proxy                      your app ──> NeuralSplice :18092 ──forwards as is──> llama.cpp / Strata / oMLX / mlx-serve
```

## Measured speedups

Compare each managed run with plain decode on the same hardware and
weights, not with other rows. XKV is a separate translation qualification:
the RTX 5060 Ti prefills, then 7.5 GB of KV moves over loopback for the
M1 Max MLX receiver to decode 24 tokens. The baseline is **MLX alone**,
not a standalone CUDA run. This tests state transfer, not whether a 0.6B
model needs two GPUs.

| Path | Hardware | Model | Speedup | Parity |
|---|---|---|---:|---|
| xkv-bridge 64K qualification, wall time vs MLX alone (47.48 vs 339.90 s) | M1 Max iGPU (Vulkan) + RTX 5060 Ti | Qwen3-0.6B bf16 | 7.16x | exact, 4/4 ABBA pairs |
| NeuralSplice managed decode, Strata Q4Lite + DFlash2 (`303.79` vs `138.27` tok/s decode; `280.35` pooled HTTP wall) | RTX 3090 | Qwen4-35B-A3B Compact | 2.20x | 48/48 legs + 12/12 cross-binary FNV-64 |
| NeuralSplice managed decode, static K=3 + 1.7B draft | DGX Spark GB10 | Qwen3-32B Q4_K_M | 1.84x | 48/48 runs token-identical |
| NeuralSplice managed decode, static K=3 + 1.7B draft | DGX Spark GB10 | Qwen3-14B Q4_K_M fine-tune | 1.43x | 48/48 runs token-identical |
| NeuralSplice managed decode, llama.cpp + DFlash2 | DGX Spark GB10 | Qwen4-35B-A3B-UD-Q4_K_M | 1.37x | 132/132 legs |
| NeuralSplice managed decode, ngram-simple drafter | Apple M1 Max (Vulkan) | Qwen4-35B-A3B IQ2X-mix | 1.14x | 48/48 managed legs (84/84 total incl. stock reference and repeats) |
| NeuralSplice managed decode, DFlash2 at manual K=2 (K=3 break-even) | RTX 3090 | Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS | 1.06x | 88/88 legs |
| NeuralSplice managed decode, ngram-simple drafter | RTX 5060 Ti | Qwen4-35B-A3B IQ2X-mix | 1.06x | 48/48 managed legs (84/84 total incl. stock reference and repeats) |
| NeuralSplice managed decode, PrismML + DFlash2 | DGX Spark GB10 | Qwen4-35B-A3B-UD-Q4_K_M | 0.89x | 84/84 legs |

Receipts: [xkv-bridge long context](xkv-bridge/receipts/2026-12-14-agent-64k-abba-samehost/README.md) ·
[RTX 3090 Strata managed (303.8 decode / 280.4 HTTP wall)](receipts/2026-12-19-rtx3090-strata-e2e-managed/README.md) ·
[GB10 margin veto](receipts/2026-12-16-gb10-margin-veto/README.md) ·
[GB10 llama.cpp](receipts/2026-12-17-gb10-llamacpp-dflash2-managed/README.md) ·
[M1 Max Vulkan managed](receipts/2026-12-16-m1-max-ngram-managed/README.md) ·
[RTX 3090 llama.cpp managed](receipts/2026-12-16-rtx3090-qwen4-dflash2-managed/README.md) ·
[5060 Ti ngram managed](receipts/2026-12-16-5060ti-ngram-managed/README.md) ·
[GB10 PrismML](receipts/2026-12-17-gb10-prismml-dflash2-managed/README.md) ·
[full paper table](paper/neuralsplice.pdf)

### Engine-native reference runs (no NeuralSplice worker)

These receipts measure the underlying engines running **by themselves** —
no NeuralSplice worker took part. They are context for what each engine
achieves unaided, **not** NeuralSplice speedups, and none count toward the
table above.

| Engine run | Hardware | Model | Speedup | Parity |
|---|---|---|---:|---|
| Strata own MTP K=2 | DGX Spark GB10 | Qwen4-35B-A3B Compact | 1.48x | 24/24 legs IDENTICAL |
| Strata own MTP K=1 | RTX 5060 Ti | Qwen4-35B-A3B Compact | 1.42x | 12/12 prompts IDENTICAL |
| MLX own MTP, K=2 | M1 Max | Qwen4-35B-A3B oQ4e-mtp | 1.35x | **not token-exact (0/12 identical)** |
| Betelgeuse + DFlash2, sm_120 source build | RTX 5060 Ti | Qwen4-35B-A3B Q4_K_M | 0.94x | byte-identical |

Receipts: [GB10 Strata MTP](receipts/2026-12-17-gb10-strata-mtp-panel/README.md) ·
[5060 Ti Strata MTP](receipts/2026-12-17-strata-qwen4-compact-5060ti/README.md) ·
[MLX own-MTP](receipts/2026-12-17-m1-max-mlx-qwen4-mtp/README.md) ·
[Betelgeuse RTX 5060 Ti](receipts/2026-12-17-betelgeuse-dflash2-5060ti/README.md)

## Quickstart (4 steps)

1. **Install:** `python3 -m venv .venv && . .venv/bin/activate && python -m pip install -e ./composer -e ./layer-splice`
2. **Pick your engine pair:** `splice init` reads this machine's hardware and the engines it already has, names the
   two engines to run side by side (for example llama.cpp and Strata on an NVIDIA card, llama.cpp and oMLX on a Mac),
   and prints the install steps for whichever one is missing. `splice init --model MODEL` picks the pair that can serve
   your model, `--partner ENGINE` picks the second engine yourself (TensorFold, oMLX, Strata, vLLM, omarchy-mlx and more), and `splice init --install` runs the automated installs after asking. It states which speeds are
   measured and which are not; see [Quickstart](docs/quickstart.md#two-engines-on-your-hardware).
3. **Build the managed path:** the worker, tokenizer and door in [Serve your own model](docs/standing-service.md#serve-your-own-model)
4. **Serve your model.** `splice up MODEL.gguf` or `splice up MODEL.strata`, then point your client at `http://127.0.0.1:18092/v1`.

**`splice up` with no model is not step 4.** Discovery may start a proxy instead.
[Check the serving mode and counters](docs/quickstart.md#confirm-it-is-working) after a greedy request.

## Paste this into your coding agent

````text
Set up NeuralSplice on this machine. Do all 5 steps. Never stop before step 5.
1. Install this repo: python3 -m venv .venv && . .venv/bin/activate && python -m pip install -e ./composer -e ./layer-splice
   Then run `splice init --json`: it names this hardware, the engines found and the two-engine pair. Ask the user before running `splice init --install` or any listed step.
2. Build the managed path as docs/standing-service.md "Serve your own model" lists it (patched llama.cpp, ls-worker-llamacpp, ls-tokenizer, splice-core). Ask the user before downloading sources or weights.
3. Start managed decode with the user's model: `splice up MODEL.gguf` (binds http://127.0.0.1:18092). Do not use bare `splice up` here: discovery can fall back to forwarding without acceleration.
4. Repoint the client base URL to http://127.0.0.1:18092/v1 (model ID from GET /v1/models). Send one streaming chat completion and confirm it streams.
5. Verify speculation is live: GET http://127.0.0.1:18092/v1/splice/stats must show requests > 0 and spec.offered > 0. A 404 means no NeuralSplice decode is on the port (a proxy is running, or the log shows `[splice] direct:` because a plain server won the startup trial): report "not accelerated", never a speedup. Then print a 5-line before/after summary: direct engine vs NeuralSplice (tokens/s, time to first token, identical output yes/no, stats counters, next step).
````

The GGUF example above starts on one GPU or laptop. For Strata, follow
[the Q4Lite worker build](docs/standing-service.md#strata-q4lite-on-rtx-3090) instead.

[Full runbook and live checks for coding agents](AGENTS.md)

## One GPU, 22% more tokens per second

On one RTX 5090, Neural Reflex reused phrases from the prompt. Qwen3-14B
checked the guesses in batches. No second model. **All 2,560 greedy token
IDs matched** the plain server across ten held-out prompts in both orders.

| Qwen3-14B Q4_K_M | Tokens/s | Exact responses |
|---|---:|---:|
| Plain llama-server | 134.29 | 20/20 |
| Native draft-simple | 136.03 | 8/20 |
| NeuralSplice K=0 (no speculation) | 139.18 | 20/20 |
| Best fixed model draft, K=1 | 149.46 | 20/20 |
| Native ngram-simple, N=M=3 | 156.34 | 12/20 |
| Neural Reflex, history lookup | 164.42 | 20/20 |

Lookup gained **22.4%** over plain llama-server and **18.1%** over the
same NeuralSplice server at K=0. Only the latter holds the serving path fixed.

Native controls ran unmodified. NeuralSplice used the [Blackwell patch](layer-splice/native/llama-cuda-verify.patch).
Patched builds now enable exact batched verification automatically on eligible
hardware and models. Set `LS_CUDA_VERIFY=0` to turn it off.

[Raw calls and token IDs](layer-splice/receipts/2026-12-13-neural-reflex-5090-heldout.json) ·
[Per-task results, limits and reproduction](docs/BENCHMARKS.md#held-out-rtx-5090)

## What runs where

**Serve modes — what is actually accelerating.** A splice deployment runs in
exactly one of these modes; each splice door states its mode on `/health`
and `/v1/splice/stats` (`"mode"` + `"spec_decode_active"`), and the startup
log prints it:

- **`http-proxy`** — `splice-engine-door` routes by model ID to engine-native
  decode over plain HTTP. **No Splice spec-decode is active**: token counts
  come from the engine; `spec.offered`/`accepted` are honestly zero. Do not
  read proxying as acceleration.
- **`managed-decode`** — the single-model splice door drives the decode loop
  itself with draft/verify active; `spec` counters and `decode_tok_s` are
  real ([formats](docs/metacontroller-formats.md#native-serving-floor-splice-door-serve)).
  This label appears on both `/health` and `/v1/splice/stats`.
- **`xkv-bridge`** — a split route whose decode side serves through
  [xkv-bridge](xkv-bridge/README.md). The bridge is its own service surface
  (`python -m xkv.service`), not a splice door, so there is no third door
  label today: the composer's split-route selection names the bridge, and a
  bridged deployment's doors still carry one of the two labels above per
  hop. If a bridge-side door label ships later, this section is where it is
  defined.

- **One endpoint.** `splice-engine-door` routes by model ID (mode
  `http-proxy`). For acceleration,
  [the single-model supervisor](docs/metacontroller-formats.md#native-serving-floor-splice-door-serve)
  compares routes with standalone servers at startup. If standalone
  wins, it takes over the port directly. No proxy stays in the way.
- **Neural Reflex (Tier 1).** The CPU loop targets L1 cache and a decision in
  under 5 microseconds. It averaged 0.3 to 0.5 microseconds in the run above,
  excluding history search. The target model discards the first wrong guess
  and all guesses after it.
- **[Neural Conductor](layer-splice/tier2-ane/README.md) (Tier 2, experimental).**
  The [ANE prototype](layer-splice/receipts/tier2-ane-prototype-verify.json)
  measured 385.7 µs median across 300 runs and matched CPU decisions on
  120 simulated and replayed windows. This is not a serving gain. The paper's
  CPU sidecar cost 2.1% versus Tier 1 alone; the GB10 veto reached 0.76x
  and 0.96x static speculation.
- **[Shared memory across engines](xkv-bridge/README.md).** On compatible split
  routes, `xkv-bridge` converts the live KV cache between layouts and precisions.

[Lean 4 proofs](formal/lean/) and a [TLA+ model](formal/SpecFabricRollback.tla)
cover protocol models. Lean checks rollback, the linear llama.cpp recurrent
ring (width ≤ 4) and seqlock publication, not CUDA kernels or Strata's
eight-node tree. GPU numerics require runtime calibration and parity tests.

[Engine support](layer-splice/ENGINE-MATRIX.md) · [OECP-1 Engine Standard](docs/standard/README.md) · [Add an adapter](docs/EXTENDING.md) ·
[Apache 2.0](LICENSE) · [Notices](NOTICE)
