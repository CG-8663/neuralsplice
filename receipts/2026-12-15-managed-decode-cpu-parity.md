# Managed decode (LSP1_MANAGED) with an in-worker drafter: CPU raw-ID parity

Date: 2026-12-15. Lane: agent-frontier. Host: x86_64 Linux container, 24
cores, no GPU, shared with other lanes (load average 80-130 during every
run). **Correctness receipt only: every microsecond figure taken here was
measured under that load and says nothing about speed.**

## What ran

`layer-splice/native/test_managed_live.py` against `ls-worker-llamacpp`
built on llama.cpp `fb8774a79` + `llama-cuda-verify.patch`, CPU build with
`llama-common`, `--n-gpu-layers 0`.

For each prompt the gate takes a reference from a worker with **no drafter
attached**, one token per record, then requires the same raw IDs from a
second worker that has the drafter attached, through:

1. `LSP1_MANAGED` rounds at the requested K,
2. `LSP1_MANAGED` rounds at K = 0 and its own plain decode (drafter attached
   but not proposing),
3. `LSP1_MANAGED` rounds with a wire COMMIT rollback after every third round,
4. `splice-core drive --managed-decode` on a fresh worker,
5. `splice-core serve --managed-decode`: three HTTP requests on one resident
   worker, then `/v1/splice/stats`.

Every reply's counts record is checked against its tokens. The managed
worker must also have logged the admission line: the target's logits were
bitwise identical with and without the drafter attached.

## Results (every run `rc=0`, PASS, on the final worker source)

Each line of the gate's output ends `N/N IDs identical`; the last line of
every run was `PASS managed decode: ... (managed, K=0, plain, rollback,
drive, door)`.

| Target | Rollback path | Drafter (`--draft-spec`) | Prompts x IDs | Offered | Accepted |
|---|---|---|---|---:|---:|
| Qwen3.8-27B Q4_K_M (qwen35 hybrid, embedded NextN head) | snapshot, scalar prefix VERIFY | `draft-mtp`: the target's own NextN head, fed the target's hidden rows | 2 x 16 | 29 | 19 |
| Qwen3-4B-Instruct-2507 Q4_K_M (dense) | `seq_rm`, 3-row VERIFY | `draft-simple`, Qwen3-0.6B Q4_K_M | 3 x 48 | 123 | 78 |
| Qwen3-0.6B Q4_K_M (dense) | `seq_rm`, 3-row VERIFY | `ngram-simple,draft-simple`, same model | 3 x 64 | 126 | 125 |
| Qwen3-0.6B Q4_K_M (dense) | `seq_rm`, 3-row VERIFY | `ngram-simple,ngram-mod` | 3 x 96 | 46 | 45 |
| Qwen3.5-0.8B Q4_K_M (qwen35 hybrid) | snapshot, scalar prefix VERIFY | `ngram-simple` | 3 x 96 | 54 | 51 |

Offered/accepted are the leg-1 totals.

- **Row 1 is the target-hidden-state case.** `draft-mtp` cannot run in a
  separate drafter process: it reads the target context's final hidden row
  for every token. Prompt 0: 18 offered, 8 accepted; prompt 1: 11 offered,
  11 accepted; `drive`: `spec 11/11`; door: `spec={'offered': 40,
  'accepted': 30, 'accept_rate': 0.75}`, `managed={'rounds': 15,
  'verify_rows': 45, ...}`. The model file is a fine-tune of Qwen3.8-27B
  (`general.name` "Qwen3.8 27B Heretic Ara").
- **Row 2 is the one with heavy disagreement**: 45 rejected proposals, each
  trimmed inside its round, IDs still equal on every leg. Its door leg
  reported `spec={'offered': 54, 'accepted': 25, 'accept_rate': 0.463}` and
  `managed={'rounds': 32, 'verify_rows': 86, ...}` on `/v1/splice/stats`.
- The dense rows asked for K = 3; the worker capped proposals at 2
  (`verify_limit - 1` on CPU) and the counts record says so.

## Two defects the 27B run found, both fixed in this change

1. llama.cpp does not load a target's NextN tensors unless
   `llama_model_params.load_mtp` is set. The first run aborted inside
   llama.cpp (`MTP block missing nextn.eh_proj`). The worker now sets it for
   `draft-mtp` and refuses a target without a NextN head by name.
2. The admission probe then **refused** the drafter: target logits changed
   with it attached. The cause was the probe's own prefill shape. It asked
   for logits on the last prefill row only; a CPU worker's prefill outputs
   every row. `draft-mtp` reads the final hidden row of all tokens, so in the
   probe it turned a one-row last layer into a 48-row one and the last row's
   logits moved in the low bits. The probe now uses the worker's own
   output-row rule, and the 27B target is admitted.

   The same arithmetic is why the probe exists. On CUDA the worker does
   request only the last prefill row, so a drafter that taps every row's
   final hidden state would change that row's computation there. Whether it
   changes the bits depends on the backend; the probe decides per start and
   the worker exits rather than serve if it does. Not measured on a GPU.

## The gate can fail

Three hand mutants of the worker, each run through the same gate on
Qwen3-0.6B with `ngram-simple`:

| Mutant | Gate result |
|---|---|
| managed round skips its COMMIT | `prompt 1: managed IDs differ at 41` |
| every proposal counted as accepted | `prompt 1: managed IDs differ at 21` |
| reply without the `MANAGED_DONE` ack | `no managed ack, flags=0x8` |

## Not run here

- **DFlash2.** No DFlash2 drafter GGUF is on this host, and the repo rule is
  to ask before downloading weights. It goes through the same
  `LsSpecDrafter` path as the runs above. Unproven: its tap capture under
  the admission probe, and its acceptance through MANAGED rounds.
- **Qwen4-35B-A3B** as the target. One `draft-mtp` attempt on its embedded
  NextN head: the 36 GB mmap was evicted under host memory pressure
  (resident file pages fell from 30 GB to 6 GB) and the drafter-free
  reference had not finished after 34 minutes. Stopped; no result.
- **CUDA**: the calibrated 4-row VERIFY, the Qwen4 split-verify rollback
  ring and the top-2 sampler path. A managed round calls the same VERIFY and
  COMMIT code as the wire ops, and `formal/lean/NeuralSplice/Ring.lean` proves the
  ring covers every managed round, but none of it ran on a GPU here.
- No speed measurement of any kind.

Command for the open legs, on a host with the weights (GB10 / RTX), with the
verify environment that host's receipts use:

```sh
cd layer-splice/native
LLAMA_BUILD=<llama build> python3 test_managed_live.py <Qwen4-35B-A3B Q4_K_M> \
    --draft-model <dflash2 GGUF> --n-gpu-layers 999 --n-ctx 8192 --k 3 --n 128
```
