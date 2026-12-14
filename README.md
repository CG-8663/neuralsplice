# NeuralSplice

**NeuralSplice puts a two-tier AI inside your AI:** Neural Reflex reacts in
microseconds on CPU to hardware drift and faults, while Neural Conductor runs
on an idle NPU to steer engines, experts, and coherence across the run.

**Neural Reflex (Tier 1, under 5 microseconds on host CPU L1).** The spinal
reflex arc, like pulling your hand off a hot stove before the signal even
reaches your brain. It senses latency and contention drift and bad drafts in
microseconds and steers around them on any single GPU or laptop, with zero
clustering required.

**Neural Conductor (Tier 2, under 1 ms async on an idle NPU/ANE, 0% GPU/VRAM).**
Optional and experimental today. The conductor watching the whole orchestra:
it reads serving telemetry and entropy trajectories off the GPU to advise on
reasoning loops, active experts, and phase handoffs, without taking cycles
from the GPU.

Start on one GPU or one laptop (Linux NVIDIA/AMD/Intel or Apple Silicon), out
of the box. When you add a second GPU or machine, NeuralSplice translates the
model's working memory (`xkv-bridge`) across engines automatically on
compatible parity-gated split routes.

**NeuralSplice is not another inference engine.** Instead of locking you into
one engine and its weakest step, it sits above the engines you already run
(llama.cpp, MLX, oMLX, vLLM, SGLang, TensorFold, BARE, and more), benchmarks
each stage on your exact hardware, and transparently routes each step to
whichever engine and chip wins, using them interchangeably behind one
OpenAI-compatible port.

## Try it in 60 seconds

From this checkout with Python 3.11+ and Zig 0.17.1:

```sh
python3 -m venv .venv && . .venv/bin/activate
python -m pip install -e ./composer
splice up
```

`splice up` finds running engines, times them and starts the native Zig
server. Point your OpenAI client at `http://127.0.0.1:18092/v1` with
the model ID it prints.

No model running? `splice engines install` recommends an engine for your
chip and asks before installing. Start it with your model, then run
`splice up` again. Model downloads and installation take extra time.

Want Neural Reflex inside the decode loop? [Build the workers](docs/standing-service.md#serve-your-own-model)
and run `splice up MODEL.gguf`. An existing server controls its own decoding.

[Setup and live checks for coding agents](AGENTS.md)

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

Native controls ran unmodified. NeuralSplice used the [Blackwell patch](layer-splice/native/llama-cuda-verify.patch).
Patched builds now enable exact batched verification automatically on eligible
hardware and models. Set `LS_CUDA_VERIFY=0` to turn it off.

[Raw calls and token IDs](layer-splice/receipts/2026-12-13-neural-reflex-5090-heldout.json) ·
[Per-task results, limits and reproduction](docs/BENCHMARKS.md#held-out-rtx-5090)

## What runs where

- **One endpoint.** `splice-engine-door` routes by model ID. For acceleration,
  [the single-model supervisor](docs/metacontroller-formats.md#native-serving-floor-splice-door-serve)
  compares routes with standalone servers at startup. If standalone
  wins, it takes over the port directly. No proxy stays in the way.
- **Neural Reflex (Tier 1).** The CPU loop targets L1 cache and a decision in
  under 5 microseconds. It averaged 0.3 to 0.5 microseconds in the run above,
  excluding history search. The target model discards the first wrong guess
  and all guesses after it.
- **[Neural Conductor](layer-splice/tier2-ane/README.md) (Tier 2).** The optional
  NPU sidecar runs asynchronously. It can tell Neural Reflex to stop speculating
  without making the model wait for a prediction.
- **[Shared memory across engines](xkv-bridge/README.md).** On compatible split
  routes, `xkv-bridge` converts the live KV cache between layouts and precisions.

[Lean 4 proofs](formal/lean/) and a [TLA+ model](formal/SpecFabricRollback.tla)
check the rollback rules that keep rejected guesses out of the answer.

[Engine support](layer-splice/ENGINE-MATRIX.md) · [Add an adapter](docs/EXTENDING.md) ·
[Apache 2.0](LICENSE) · [Notices](NOTICE)
