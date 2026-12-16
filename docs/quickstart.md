# Quickstart

[Documentation home](README.md) · Next: [Architecture and three-tier control](architecture.md)

NeuralSplice only helps when it runs in front of an engine. Installing an engine is step two of three, not the finish line. This page gets a client talking to `http://127.0.0.1:18092/v1` and shows how to confirm what the door is doing.

## What you need

- Linux or macOS, Python 3.11 or newer, `make` and a C compiler.
- One GPU or one laptop is enough: NVIDIA, AMD or Intel on Linux, or Apple Silicon. No cluster is required.
- A model you already use, and an engine that serves it: llama.cpp, Strata, oMLX or mlx-serve.

Use local endpoints and a model you chose. NeuralSplice never installs a driver, downloads weights or replaces a running service without being asked.

## Three steps

**1. Install.** From the checkout root:

```sh
python3 -m venv .venv && . .venv/bin/activate
python -m pip install -e ./composer
```

**2. Start an engine with your model.** If you do not have one running, ask what fits this hardware:

```sh
splice engines recommend
splice engines install      # optional, and it asks first
```

Then start the engine and wait for its `/health` or `/v1/models` to answer. For example, with llama.cpp:

```sh
llama-server -m "$TARGET" -a local --host 127.0.0.1 --port 8080
```

**3. Put NeuralSplice in front of it.**

```sh
splice up
```

`splice up` discovers the engines running on this machine, measures them, and binds the front door on `127.0.0.1:18092`.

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
