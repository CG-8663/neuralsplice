# Neural Conductor

[Documentation home](README.md) · Previous: [xkv-bridge long context](xkv-bridge-long-context.md) · Next: [Benchmarking and parity](benchmarking-and-parity.md)

The Neural Conductor is the optional third tier of control: an advisor that watches the machine NeuralSplice lands on and recommends how hard to work, rather than deciding for the request. It is experimental, and it is off unless you turn it on.

## What it measures

On the first `splice serve`, before the model loads, NeuralSplice profiles the host:

- the chip and the accelerators it has,
- sustained RAM read bandwidth,
- storage sequential and random read speed,
- the live power mode.

Those numbers set where the KV cache spills from RAM to SSD: a fast SSD admits the spill earlier, a slow one is held back until pressure forces it, and on battery the spill is deferred because the I/O costs energy. The profile is cached and re-read in place when the power mode changes during serving.

The Conductor adds a second, slower view on top: it polls host signals — RAM and SSD bandwidth under load, power mode — and feeds them into the spill policy and the draft policy, so the door adapts to a machine that is busy or on battery instead of serving one fixed plan.

## What it can and cannot do

- Advice is advisory. Missing, stale or torn advice is ignored, so the Conductor can never stall decoding.
- It never changes a token. Draft proposals still go through verification by the target model, and every speedup still passes the parity gate.
- Nothing is estimated. A quantity that cannot be measured is recorded as unmeasured, and an unmeasured host is priced the same as an unprofiled one.

## Turn it on

```sh
splice serve --metacontroller online --meta-max-k 3 MODEL.gguf
```

`--metacontroller online` lets the in-process controller choose how many tokens to draft each round, up to `--meta-max-k`. Add the advisory worker to let the Conductor steer from a separate process over a shared-memory channel; each leg reports `tier2_polls`, `tier2_overrides` and `tier2_stale` in the stats endpoint so you can see how much the advisor actually changed. An override count of zero means the advisor agreed with the default policy on every poll.

Check it with:

```sh
curl -fsS http://127.0.0.1:18092/v1/splice/stats
```

## Where to go next

- [Benchmarking and parity](benchmarking-and-parity.md): how the Conductor's effect is measured.
- [Troubleshooting](troubleshooting.md): when drafts are not offered.
