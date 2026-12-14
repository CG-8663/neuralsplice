# GAP 2D receipt: reproducible x86 multi-GPU composition attempt on CloudRift (2x RTX 4090)

Date: 2026-12-13/14 UTC. Instance: `w72-gap2d-2x4090`
(`918771fc-f765-11f1-a000-0b774e80c167`, type `rtx49-10-36-635-kn3-packed.2`,
2x RTX 4090 24 GB, 20 vCPU, 72 GB RAM, ap-east-tw-kn-3, $0.78/hr in CENTS=78).

## Status: NOT COMPLETED — the composition-beats-standalone gate was NOT met.
The standalone arm measured and banked; the composed arm stalls at the first
LSP1 handoff with the blocker precisely localized (below). No claim of a win
is made. Instance TERMINATED and verified Inactive / resources_released=True
(918771fc final list match, this report). Account Active remaining after
termination: 1 (`fanatical-meeting-0281` — another lane's, untouched).
Spend: ~$1.30 total across 4 rent attempts (the three failed/short tries
included), all under the $25 slice cap.

## What MEASURED clean (the standalone baseline, 4 matched legs)

llama.cpp CUDA (patched `fb8774a7` + ls-partial + cuda-verify patches,
nvcc 12.0, sm89), Qwen4-35B-A3B unsloth UD-IQ1_M (20.8 GiB, 40 layers),
512 synthetic-id prompt, 256-token greedy decode, whole model on GPU 0:

| leg | wall s | prefill s | decode |
|---|---:|---:|---|
| ma1 | 7.99 | 5.709 | 2.273 s (112.6 tok/s) |
| mb1 | 8.22 | 5.944 | 2.267 s (112.9 tok/s) |
| mc1 | 8.00 | 5.791 | 2.202 s (116.3 tok/s) |
| md1 | 8.13 | 5.891 | 2.233 s (114.7 tok/s) |

All four legs token-identical (`220 16 15 15 ...` — degenerate output is
expected from synthetic random-id prompts; both arms used the same ids).
Monotonic clock ABBA order A/B/B/A/A/C/C/D; arms were mono-only because the
draft arms could not run (below).

## What BLOCKED the composed arms (4 legs, each stalled the full 600 s drive timeout)

The layer-split wiring (ls-worker A `--layers 0:20 --first` on GPU0 chained
via LSP1 mid channel to ls-worker B `--layers 20:40 --last` on GPU1) never
completed the first handoff, across three ring sizes (8 KiB, 8 KiB, 4 MiB)
and both dtype declarations (u32, f32):

1. Worker refuses an `f32`-typed mid channel outright (`bad dtype f32`) —
   the llamacpp worker's LSP1 open accepts only u32-typed channels.
2. With a u32 mid ring, worker A loads and worker B loads, but the drive
   times out: worker A's prefill hidden-state frame ([1,512,2048] f32
   bit-cast = 4 MiB) is never consumed across the handoff — the exact
   record/handshake contract between a `--first`-only producer and a
   `--last`-only consumer is not implemented in the shipped
   `ls_worker_llamacpp.cpp` at commit `fb8774a7` + `llama-ls-partial.patch`.
3. The draft arms additionally need `dflash` context support
   (`dflash requires ctx_other to be set`) that the `fb8774a7` build lacks.

## What a completing lane needs (follow-up)

- The `llama.cpp` ls-worker's cross-worker hidden-state handoff contract
  (frame dtype, ring sizing, the producer/consumer handshake) implemented or
  documented; the GB10 receipts prove the mode ran on that node, so the
  exact worker build + wiring used there should be recovered first.
- vLLM/SGLang prefill legs stay unavailable on V100 inventory (sm_70) and
  the earlier 2x4090/2xL40S cells priced at $78-$130/hr-equivalent CENTS
  (0.78-1.30 $/hr) are viable again if a lane frees one.

## Repro commands (all on the VM)

- Build: `cd ~/gap2d/llama && cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build-cuda -j20 --target llama-server llama-cli`
- Worker: `make ls-worker-llamacpp LLAMA_SRC=$HOME/gap2d/llama LLAMA_BUILD=$HOME/gap2d/llama/build-cuda` (in `ls-native/`)
- Driver: `/tmp/run_gap2d_all.sh` (precreates LSP1 channels per leg, spawns
  mono/split workers, drives via `splice-core drive`, appends
  `/tmp/gap2d-out/summary.txt`)

## Termination proof

`POST /api/v1/instances/terminate` ById 918771fc-... → accepted; final
`instances/list` ById: `status=Inactive`, `resources_released=True`.
