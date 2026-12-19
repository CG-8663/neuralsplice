# Quickstart

[Documentation home](README.md) · Next: [Architecture and three-tier control](architecture.md)

NeuralSplice only helps when it runs in front of an engine. Installing an engine is step two of three, not the finish line. This page gets a client talking to `http://127.0.0.1:18092/v1` and shows how to confirm what the door is doing.

## What you need

- Linux or macOS, Python 3.11 or newer, `make` and a C compiler.
- One GPU or one laptop is enough: NVIDIA, AMD or Intel on Linux, or Apple Silicon. No cluster is required.
- A model you already use, and an engine that serves it: llama.cpp, Strata, oMLX or mlx-serve.

Use local endpoints and a model you chose. NeuralSplice never installs a driver, downloads weights or replaces a running service without being asked.

## Four steps

**1. Install.** From the checkout root:

```sh
python3 -m venv .venv && . .venv/bin/activate
python -m pip install -e ./composer -e ./layer-splice
```

**2. Pick your engine pair.** If you do not know what fits this hardware, or you have no engine yet:

```sh
splice init                       # hardware, engines found, the pair for this machine, what is missing
splice init --model "$TARGET"     # the pair that can serve this model
splice init --install             # run the automated installs, asking first
```

`splice init` changes nothing without `--install`. It exits 0 when both engines are present and 1 when the pair is incomplete, and it always ends with a runnable command or numbered steps. Run it again after you finish the steps. `splice engines recommend` answers a different question: what would beat the engine you already run.

**3. Build the managed path.** Follow [Serve your own model](standing-service.md#serve-your-own-model) for GGUF (`llama.cpp`) or [Serve Qwen4 Compact on an RTX 3090](standing-service.md#serve-qwen4-compact-on-an-rtx-3090) for `.strata` packs.

**4. Start managed decode on `127.0.0.1:18092`.**

```sh
splice up MODEL.gguf                     # GGUF via llama.cpp worker
splice up Qwen4-35B-A3B-Compact.strata   # Strata Q4Lite + DFlash2 (default 256K context)
```

Bare `splice up` (with no model argument) only forwards to an already-running engine by model ID and adds zero speculative speedup.

## Two engines on your hardware

The pair is a managed-decode engine (`llama.cpp` for GGUF, or `Strata` Q4Lite for `.strata` packs) plus one more engine for your hardware:

| Hardware | Second engine for a model you did not name | Other engines it lists |
|---|---|---|
| NVIDIA CUDA | TensorFold | vLLM (safetensors); Strata for Qwen4-35B-A3B packs; tqLLM beside the PrismML fork for PTQ1_0 ternary weights |
| macOS, Apple Silicon | oMLX | TensorFold (one Homebrew command); mlx-serve for DeepSeek-V4.1 |
| Linux, Apple Silicon | omarchy-mlx | TensorFold, a development path (patched, one workload recorded) |
| AMD RDNA4 (Vulkan or ROCm) | TensorFold (AMD ROCm/HIP, an R9700 check recorded) | omarchy-mlx, a documented development path on non-Apple GPUs; Plasm, as its authors report |
| Other AMD, Intel Arc | omarchy-mlx, the same development path | Plasm on Strix Halo |
| CPU only | none verified | |

`splice init --partner ENGINE` pairs llama.cpp with any engine the table lists for your hardware (TensorFold is `--partner tensorfold`), and refuses with the list of engines it does have when you name one it does not.

The table ranks by evidence strength, not by speed. Among rows of equal evidence, the one whose upstream docs name a checked card of your class comes first. `splice init` prints each pair's pinned receipts, including the losses, and says "not measured" for any engine with no receipt on that hardware. Managed-decode speed receipts cover `llama.cpp` (GGUF) and `Strata` Q4Lite (`.strata`, including 303.79 tok/s short-prompt decode and 256.7 tok/s warm code decode at 240K context on an RTX 3090); other engines stay unmeasured under NeuralSplice until a receipt says otherwise. On your machine, `splice up` benches every engine it finds, and `splice up MODEL.gguf` keeps managed decode only when its text is identical to the standalone server's and its median is lower.

Each engine reads its own weight format: GGUF for llama.cpp, MLX directories for oMLX and omarchy-mlx, `.strata` packs for Strata. Keep one copy of the model per engine. NeuralSplice never downloads weights for you.

## Repoint the client

Set the client's base URL to `http://127.0.0.1:18092/v1` and use the exact model ID that `GET /v1/models` returns.

```sh
curl -fsS http://127.0.0.1:18092/v1/models
```

Send one streaming completion and confirm you get streamed deltas and one terminal `[DONE]`:

```sh
curl -fsSN http://127.0.0.1:18092/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","prompt":"List five primes:","temperature":0,"max_tokens":16,"stream":true}'
```

## Confirm it is working

```sh
splice doctor
curl -fsS http://127.0.0.1:18092/v1/splice/stats
```

`splice doctor` probes the door's readiness endpoint and exits 1 when it is not ready. The stats endpoint is the live counter page. `requests` counts calls the door served. `spec.offered` counts draft tokens offered to the target model for verification; it is above zero once speculation is active.

Then compare the same greedy prompt directly and through the door. The text must be identical:

```sh
for port in 8080 18092; do
  curl -fsS "http://127.0.0.1:$port/v1/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"local","prompt":"List five primes:","temperature":0,"max_tokens":16}'
  echo
done
```

This checks text. [Benchmarking and parity](benchmarking-and-parity.md) covers token-ID parity and timing.

## Serve a model with managed decode

Fronting a running engine gives you one port and measured routing. To have NeuralSplice run the decode loop itself, with Neural Reflex choosing how much to draft on every round, hand it the model:

```sh
splice up MODEL.gguf
```

This runs the single-model supervisor in the foreground. At startup it trials the managed path against the standalone servers installed on the machine. If a standalone server is faster on the trial, that server takes over the port directly, with no proxy left in the way. If the managed path wins, it keeps the port and keeps checking itself against the measured floor.

Managed decode on llama.cpp needs a patched build in a separate checkout. [Standing service](standing-service.md#serve-your-own-model) has the build commands and the pinned revision.

## Run it as a service

```sh
splice install
```

This prepares the same route and installs the platform service: a systemd user unit on Linux, a launchd agent on macOS. [Standing service](standing-service.md) covers the files it writes, LiteLLM, and OpenAI client settings.

## Add a second GPU or machine

Nothing changes in the client. When a second engine appears, `splice up` measures it and the link to it. On compatible routes that pass the parity gate, [xkv-bridge](xkv-bridge-long-context.md) moves the model's KV cache between engines so one can prefill while the other decodes.

## Using a coding agent

Paste the block from the [repository README](../README.md#paste-this-into-your-coding-agent) into your agent, or point it at the [agent runbook](../AGENTS.md). Both walk the same steps and end with a before and after summary.

## Where to go next

- [Architecture and three-tier control](architecture.md): what the door does with each request.
- [Engine compatibility matrix](engine-compatibility.md): what is verified on which engine.
- [Troubleshooting](troubleshooting.md): when `splice doctor` exits 1.
