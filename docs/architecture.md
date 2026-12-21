# Architecture and three-tier control

[Documentation home](README.md) · Previous: [Quickstart](quickstart.md) · Next: [Engine compatibility matrix](engine-compatibility.md)

NeuralSplice is not an inference engine. It is a layer in front of the engines you already run. This page describes its parts, the three tiers of control that decide what happens to a request, and the rule that keeps output identical to the plain engine.

## The shape

```
your app ──OpenAI API──> NeuralSplice :18092 ──fastest measured route──> llama.cpp / Strata / oMLX / mlx-serve
                              │
                              ├── draft, verify, rollback on every decode round
                              ├── KV cache handoff between engines (xkv-bridge)
                              └── live counters: GET /v1/splice/stats
```

One port, one API. The client does not know or care which engine answered.

## The parts

The repository is split into lanes. A lane's code never imports another lane's; they talk only through wire formats and typed protocols, and `tools/boundaries.py` enforces that on every merge.

| Lane | What it owns |
|---|---|
| `composer/` | The `splice` command: engine discovery, host and link probes, the planner, and the router |
| `layer-splice/` | The `lsp1` shared-memory tensor bus, the per-engine workers, and `splice-core`, the native front door that hosts Neural Reflex |
| `spec-fabric/` | Speculative decoding across hosts: the draft and verify protocol with integrity checks and bounded replay |
| `xkv-bridge/` | The KV cache wire format, the per-engine translators, and the layer-pipelined transport |
| `formal/` | The TLA+ model and the Lean 4 proofs of the rollback rules |

## Three tiers of control

Control is layered by timescale. Each tier works at the speed its decision needs, and no tier waits on a slower one.

| Tier | Where it runs | Timescale | What it decides |
|---|---|---|---|
| The front door | Host CPU | At startup, and per request | Which engine or plan serves the request, and whether the managed path has earned the port |
| Tier 1, Neural Reflex | Host CPU, in L1 cache | Under 5 microseconds per decision | How many tokens to draft this round, when to stop drafting, when to fall back |
| Tier 2, Neural Conductor | An idle NPU or ANE, asynchronously | Under a millisecond, off the decode path | Advice across the whole run: stop speculating, reasoning loops, where the KV cache spills |

The code numbers the two controllers inside the decode loop Tier 1 and Tier 2. The front door is the tier above them.

### The front door: route

At startup the door measures what it can use. `splice up` probes each engine on the machine, fits a prefill and decode cost model for it, and probes the link to any peer. The planner turns those measurements into crossover segments: for each prompt length, the mode that is fastest.

The door then holds itself to a floor. Before the managed path keeps the port, it must beat the fastest native standalone server found on the machine, including that server's own built-in speculation modes. A win requires identical text and token counts, lower median and total wall time on the short trial, and lower wall time on a separate 128-token prompt with identical token IDs. Without that proof there is no promotion. If the native server wins, it takes over the public port directly and no proxy stays in the path.

A winning managed plan keeps checking itself on completed requests. On a tie or a slowdown it drains the requests it has admitted and exits with status 75, which tells the supervisor to switch.

### Tier 1: Neural Reflex

Neural Reflex is the reflex arc. It runs inside `splice-core` on the host CPU and makes one decision per decode round: draft K tokens, or draft none.

It reads eight live features before every action: context length, the previous draft width, acceptance rate, mean logit margin, entropy, engine load, a latency drift ratio and a divergence-risk signal. In online mode it scores each draft depth with a per-pull discounted bandit that learns from measured round cost, so it adapts to the prompt, the model and the load on the machine without a trained predictor. Safety vetoes sit outside the score: a repetition loop or a collapse disables the shortcut regardless of what the bandit prefers.

The design target is a decision in under 5 microseconds. In the held-out RTX 5090 run the controller reported a mean of 0.3 to 0.5 microseconds per decision, excluding the history search.

The simplest policy is also the one that has cleared promotion: history lookup. When the last three tokens match a suffix seen earlier in the context, Reflex offers up to three tokens that followed it last time. No second model is involved.

### Tier 2: Neural Conductor

Neural Conductor watches the whole run from an accelerator the GPU is not using. It reads a window of telemetry through a shared-memory page and writes back advice with an expiry. Reflex polls that page without blocking. Missing, stale or torn advice is ignored, so the Conductor can never stall decoding.

It is optional and experimental. [Neural Conductor](neural-conductor.md) covers what it measures and how to enable it.

## Draft, verify, rollback

Every speedup in the decode loop comes from one mechanism, and the mechanism is exact.

1. **Draft.** Something cheap proposes the next few tokens: a history match, a smaller model, or an engine's native draft head.
2. **Verify.** The target model scores the anchor token plus the proposals in one batched pass.
3. **Commit or roll back.** The longest prefix of proposals that matches the target's own greedy choice is committed. The first wrong guess and everything after it is discarded, and the KV cache is trimmed back to the last committed token.

The target model checks every draft. A draft can only save time; it cannot change a token.

Batched verification has to be bit-exact to be allowed. On a patched llama.cpp CUDA backend, eligible workers compare every logit of every batched row against serial single-row decodes before they signal readiness, at widths 2 through 4 and at two prefix lengths. A failed check, an unsupported shape or a stock backend keeps verification at width 1. `LS_CUDA_VERIFY=0` forces width 1.

The rollback rules are machine-checked. A TLA+ model covers draft, verify and KV rollback across two hosts with retransmitted steps, and Lean 4 proofs cover greedy rollback, the shared-memory sequence counter and the recurrent-state ring. [Benchmarking and parity](benchmarking-and-parity.md#formal-proofs) lists what each proves.

## Moving memory between engines

A KV cache is tied to the engine that built it: its layout, its RoPE order, its rotation and its quantization blocks. `xkv-bridge` defines one canonical wire form and a translator per engine, so a cache prefilled by llama.cpp on a CUDA card can be decoded by MLX on a Mac. The stream is pipelined layer by layer, so the decoder waits only for the part of the transfer that prefill does not already cover.

The same rule applies here as everywhere else: a split route serves traffic only after it passes a parity gate against its single-engine reference. [xkv-bridge long context](xkv-bridge-long-context.md) has the measurements.

## Where tensor parallelism lives

**One engine can use several GPUs today.** Start the engine with its native
tensor parallelism (TP) settings and route to that endpoint behind `:18092`.
The engine shards each layer and runs its own collectives. NeuralSplice sees
one model endpoint, not one endpoint per rank. The optional [OECP-1 L0
descriptor](standard/SPEC.md#optional-per-model-tensor-parallelism) describes
that group. It does not create it or promise the same tokens at another TP size.

Two other splits cross engine boundaries:

- **L2 moves state.** One engine prefills and another decodes. The handoff
  carries the KV cache and, for a hybrid model, the matching recurrent GDN
  state at the same token boundary. Neither engine waits on a reduction with
  the other at every layer.
- **L3 moves activations.** A `layer_span` runs contiguous layers `[lo, hi)`.
  `sublayer_parts` can instead put attention on one engine and the MLP on
  another. Each side must advertise its part and agree on the carrier layout.

**Cross-engine TP within a layer is not an OECP-1 cut.** RDMA can move
buffers, but it does not define shard layouts, rank membership, collective
ordering or failure recovery. An all-reduce or all-gather in the decode
loop also puts link latency on the critical path for each affected layer.
Mixed vendors would need compatible collectives and a new parity check:
changing the reduction order can change a near-tied token.

## It measures the machine it lands on

On the first `splice serve`, before the model loads, NeuralSplice profiles the host: the chip, the accelerators it has, sustained RAM read bandwidth, storage sequential and random read speed, and the live power mode. Those numbers set where the KV cache spills from RAM to SSD. A fast SSD admits the spill earlier. A slow one is held back until pressure forces it. On battery the spill is deferred because the I/O costs energy.

Nothing is estimated. A quantity that cannot be measured is recorded as unmeasured, and an unmeasured host is priced the same as an unprofiled one. The profile is cached and reused on later launches, and it is re-read in place when the power mode changes during serving.

## What the client sees

- **`/v1/completions`, `/v1/chat/completions`, `/v1/models`.** The OpenAI surface, routed by model ID.
- **`/v1/splice/stats`.** Live counters: requests served and drafts offered.
- **`/v1/splice/ready`.** Readiness, which `splice doctor` probes.

When a native server has taken over the port in direct mode, the client gets that server's own API without the NeuralSplice-only endpoints. Pass `--splice-only` to keep the door and its counters regardless of the startup trial.

## Extending it

There are four seams: a new engine over the `lsp1` ABI, a new KV or recurrent-state translator, a new Reflex steering rule, and a new Conductor advisory model. [Extending NeuralSplice](EXTENDING.md) walks each one with its verification recipe.
