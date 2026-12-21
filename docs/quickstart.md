# Quickstart

[Documentation home](README.md) · Next: [Architecture and three-tier control](architecture.md)

Use an explicit model path to start managed decode, then check the live counters. A working HTTP endpoint alone does not show that the model is speculating.

## What you need

- Linux or macOS, Python 3.11+, `make`, C/C++ compilers, CMake and Zig 0.17.1. This is a source build.
- On Windows 11, install the prebuilt v1.1.0 bundle instead: clone the repo, create the venv and copy the verified exes into `.venv\Scripts\` as shown in the [README install block](../README.md#1-install). The bundle ships `splice-core.exe`, so step 3's source build is not needed on that platform.
- A compatible GGUF for llama.cpp, or a [Strata Compact pack and its companion files](standing-service.md#serve-qwen4-compact-on-an-rtx-3090) for the CUDA path.

Use local endpoints and a model you chose. NeuralSplice never installs a driver, downloads weights or replaces a running service without being asked.

## Four steps

**1. Install.** From the checkout root:

```sh
python3 -m venv .venv && . .venv/bin/activate
python -m pip install -e ./composer -e ./layer-splice
```

**2. Inspect the hardware and choose an engine pair.** Set `TARGET` to the absolute path of your `.gguf` or `.strata` file. If you do not know what fits this hardware, use `splice init` to see detected engines and the recommended pair:

```sh
splice init                       # hardware, engines found, the pair for this machine, what is missing
splice init --model "$TARGET"     # the pair that can serve this model
splice init --install             # run the automated installs, asking first
```

`splice init` changes nothing without `--install`. Exit 1 means the pair is incomplete. You only need one supported worker for the path below.

**3. Build the managed path.** Follow [Serve your own model](standing-service.md#serve-your-own-model) for the GGUF worker and tokenizer, or [Serve Qwen4 Compact on an RTX 3090](standing-service.md#serve-qwen4-compact-on-an-rtx-3090) for Strata Q4Lite and CUDA. The source build uses CMake and Zig 0.17.1.

**4. Serve a model with managed decode.**

```sh
splice up "$TARGET"
```

The endpoint is `http://127.0.0.1:18092/v1`. Leave the supervisor running. For GGUF, a faster standalone server can win the startup trial and take over the port. Strata Q4Lite uses its own in-worker DFlash2 drafter. Omitting the model runs discovery and can select a forwarding proxy instead, which adds no speculative speedup. [Repoint the client](#repoint-the-client) in a second terminal and confirm that requests are managed.

## Two engines on your hardware

The pair is a managed-decode engine (`llama.cpp` for GGUF, or Strata Q4Lite for `.strata` packs) plus one more engine for your hardware. This is a compatibility recommendation, not a speed ranking.

| Hardware | Second engine for a model you did not name | Other engines it lists |
|---|---|---|
| NVIDIA CUDA | TensorFold | vLLM (safetensors); Strata for Qwen4-35B-A3B packs; tqLLM beside the PrismML fork for PTQ1_0 ternary weights |
| macOS, Apple Silicon | oMLX | TensorFold (one Homebrew command); mlx-serve for DeepSeek-V4.1 |
| Linux, Apple Silicon | omarchy-mlx | TensorFold, a development path (patched, one workload recorded) |
| AMD RDNA4 (Vulkan or ROCm) | TensorFold (AMD ROCm/HIP, an R9700 check recorded) | omarchy-mlx, a documented development path on non-Apple GPUs; Plasm, as its authors report |
| Other AMD, Intel Arc | omarchy-mlx, the same development path | Plasm on Strix Halo |
| CPU only | none verified | |

`splice init --partner ENGINE` pairs llama.cpp with any engine the table lists for your hardware (TensorFold is `--partner tensorfold`), and refuses with the list of engines it does have when you name one it does not.

The table ranks by evidence strength, not speed. `splice init` prints each pair's pinned results, including losses, and marks unmeasured combinations. Managed-decode measurements cover llama.cpp, Strata Q4Lite and PrismML; the measured Strata Q4Lite run reached 256.7 tok/s warm code decode at occupied 240K context on an RTX 3090. On your machine, `splice up MODEL.gguf` keeps managed decode only when its text matches the standalone server's and its median is lower. These results do not guarantee a gain on another machine. See [measured speedups and run data](../README.md#measured-results-across-hardware).

Each engine reads its own weight format: GGUF for llama.cpp, MLX directories for oMLX and omarchy-mlx, `.strata` packs for Strata. Keep one copy of the model per engine. NeuralSplice never downloads weights for you.

## Repoint the client

Set the client's base URL to `http://127.0.0.1:18092/v1` and use the exact model ID that `GET /v1/models` returns.

```sh
. .venv/bin/activate
curl -fsS http://127.0.0.1:18092/v1/models
```

Replace `MODEL_ID` with the returned ID. Send a greedy completion and check for streamed text and a terminal `[DONE]`:

```sh
curl -fsSN http://127.0.0.1:18092/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"MODEL_ID","prompt":"List five primes:","temperature":0,"max_tokens":16,"stream":true}'
```

## Confirm it is working

```sh
splice doctor
curl -fsS http://127.0.0.1:18092/v1/splice/stats
```

`splice doctor` checks readiness. Look for `mode: managed-decode`, `requests > 0` and `spec.offered > 0`. `spec.accepted` counts drafts the target kept. A 404, `http-proxy` or a `[splice] direct:` startup message is not evidence of acceleration. Zero offers means this request did not demonstrate speculation. Counters alone do not establish a speedup; [compare time and greedy token IDs](benchmarking-and-parity.md) against the same model running plain.

## Run it as a service

```sh
splice install
```

This installs a discovery-based routing service, not the explicit foreground model command above. [Standing service](standing-service.md) covers systemd, launchd, LiteLLM and OpenAI client settings.

## Add a second GPU or machine

Nothing changes in the client. When a second engine appears, `splice up` measures it and the link to it. On compatible routes that pass the parity gate, [xkv-bridge](xkv-bridge-long-context.md) moves the model's KV cache between engines so one can prefill while the other decodes.

## Using a coding agent

Point your coding agent at the [agent runbook](../AGENTS.md), which walks the same steps and ends with a before and after summary.

## Where to go next

- [Architecture and three-tier control](architecture.md): what the door does with each request.
- [Engine compatibility matrix](engine-compatibility.md): what is verified on which engine.
- [Troubleshooting](troubleshooting.md): when `splice doctor` exits 1.
