# E2E: Zig door vs direct llama.cpp (spark GB10, live fleet load)

Same engine, same weights: `swift-g32` (Swift-g32-Q4_K_M) reached directly on
`127.0.0.1:8090` vs routed through the native Zig splice-engine-door on
`127.0.0.1:18092` (model alias `selfforge-35b`). Greedy, stream, logprobs on.
Run during real fleet traffic (GPU ~96% util, parallel=2 slots).

## Numbers (4 paired prompts, 80 max tokens)

| metric | direct :8090 | door :18092 |
|---|---|---|
| mean decode tok/s | 49.67 | 48.78 |
| mean TTFT | 4018 ms | 3861 ms |

Door overhead: **0.982x** decode throughput, TTFT statistically equal.
Door telemetry JSONL recorded every request server-side (hit_rate = -1,
no speculative decode upstream of this engine).

## Parity disclosure

`all_parity_token_ids: false` — 2/4 prompts diverged mid-sequence.
Control: direct-vs-direct on the same prompt diverged at token 39 under
the same concurrent load. Cause is llama.cpp continuous batching (batch
composition changes reduction order at near-tie logits), NOT the door:
the door forwards bytes verbatim. A deterministic parity row requires a
GPU-quiet slot or parallel=1; under shared load both paths are equally
non-deterministic.
