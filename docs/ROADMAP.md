# NeuralSplice performance targets

These are release goals, not measured results. See [requirements](SPLICE-REQUIREMENTS.md) for the release gates and [benchmarks](../README.md) for results and limitations.

- **Cross-host prefill:** 18×–33× lower time to first token or readiness on CUDA → Apple Silicon MLX; 20×–29× and avoiding out-of-memory failures for 27B at 16K–32K context. Report readiness, first token and full request separately against both standalone hosts.
- **Local control:** mailbox round trip under 5 µs. Neural Reflex under 5 µs per step including SPLM, online bandit under 2 µs, and under 0.02% decode overhead across supported systems.
- **Neural Conductor:** under 1 ms idle inference without GPU work, with an 8–16 token lead over the reactive watchdog on real events. Meeting the latency budget does not establish a lead-time win.

## Pre-registered comparisons

Gaps 1, 2, 3A and 3B for each of Qwen4 and Inkling-2-Mini await reviewed
baseline/candidate/candidate/baseline runs with measured wall time and
complete token IDs. Only completed quartets enter the paper; related
measurements do not fill these slots.

## Phase 2 actions

Target sampling changes, higher-precision weights, dynamic MoE expert counts (`k=4..16`, Eq. 4), and strategic cross-engine or dual-quant routing from neural advice require end-to-end verification. Encoding an action in a message does not establish that the worker executed it.
