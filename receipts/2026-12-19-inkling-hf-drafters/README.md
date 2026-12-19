# Inkling-2-Mini: plain decode won on both machines

Both Red Hat DFlash2 variants changed the prose output and slowed down decode.
Neither qualified for automatic selection. The M5 Max Linux run missed 130 tok/s.

| Device | Drafter | Decode ms | tok/s | Exact matches | Accepted / proposed |
| --- | --- | ---: | ---: | ---: | ---: |
| M5 Max Linux | none | 18240.648 | 27.849888 | 4/4 | - |
| M5 Max Linux | BF16 | 29543.576 | 17.194939 | 2/4 | 194/1228 |
| M5 Max Linux | FP8 expanded to BF16 | 31058.218 | 16.356379 | 2/4 | 182/1276 |
| DGX Spark | none | 11188.098 | 45.405394 | 4/4 | - |
| DGX Spark | BF16 | 16277.667 | 31.208404 | 2/4 | 184/1272 |
| DGX Spark | FP8 expanded to BF16 | 16628.456 | 30.550040 | 2/4 | 184/1272 |

Compare each drafter to plain decode on the same machine. The targets differ:

- M5 Max Linux, Vulkan, llama.cpp b13409: `unsloth/Inkling-2-Mini-GGUF`,
  `8078d149286eec7193795413b9e0643da6d11fa1`, UD-Q4_K_M.
- DGX Spark, GB10 CUDA, llama.cpp a4e5552db: `ggml-org/Inkling-2-Mini-GGUF`,
  `0bdc580634ceac4c4d921f452777bf44228de9af`, IQ4_NL.

## Discovery

`splice init --model thinkingmachines/Inkling-2-Mini --json` returned
`RedHatAI/Inkling-2-Mini-speculator.dflash2` from the live Hub. The card names
that exact base, sets `base_model_relation: drafter` and includes `dflash2`.
With no local GGUF, the result was `needs GGUF`.

On DGX Spark, `HF_HUB_OFFLINE=1 splice init --model "$TARGET" --json`
listed both local conversions as `pending probe`. The FP8 card names the
BF16 repo as its quantization parent. `splice up "$TARGET" --dry-run`
offered both files alongside the plain native command. The dry run only checked
candidate selection. The rates above come from independent llama-server runs.

## Measurement

Run plain, BF16, FP8, FP8, BF16, plain. Start each server with
`-m "$TARGET" -ngl 999 -fa on -c 2048 -np 1 -t 4 --no-warmup`.
For each drafter add `--spec-type draft-dflash2 --model-draft "$DRAFT" --spec-draft-n-max 4 --spec-draft-p-min 0`.
Both devices reported block size 8, mask ID 200058 and five target features.

Discard one 16-token warmup per server. Send both prompts to `/completion`
with `n_predict=128`, `temperature=0`, `seed=71`, `ignore_eos=true`,
`cache_prompt=false` and `return_tokens=true`. Prompts in order, as JSON strings:

```json
[
  "Explain how a sailboat can travel upwind. Describe the forces on the keel and sails in detail, with an example from a coastal voyage.",
  "Write a Python function that merges two sorted lists of integers. Include a docstring and tests for repeated entries.\n\n```python\n"
]
```

[All 24 requests](rows.jsonl) include token IDs and the SHA-256 of their compact JSON array.
Compare all 128 IDs to the first plain response for each prompt and device.
Both drafts first differed at index 15 on the M5 and 16 on the Spark, counting from zero.
The Python output matched every time. The server timed 127 decode steps per request.
Each rate is 508 divided by the sum of the four decode times in seconds.

## Drafter inputs

- `RedHatAI/Inkling-2-Mini-speculator.dflash2` at `9098214c221bcac1b7e8ad32761c1a9e7e736188`.
  Source SHA-256: `eb904294f6027ecbb3a9ec21fafda999a54707cb107c0ca0e8ee41847d9bd4bd`.
  GGUF SHA-256: `5898167f1ac5c7f7cacee78f8080d0d7a59dffdfd7f5be39b9523c6190b15dce`.
- `RedHatAI/Inkling-2-Mini-speculator.dflash2-FP8` at `1b70f373be48432b428decf838b3dc78ff239905`.
  Source SHA-256: `4275f3fc3c7f6590bc4e27484181a34ee2e73b983bcb606d83e2886e389bf2ce`.
  GGUF SHA-256: `8d92c73032f4fdd99e63233356d374ed3910cdaeb165814e10558cf51ea4fa6f`.

Both GGUFs use BF16. The FP8 conversion applied the 128 by 128 block scales
across 22 matrices before conversion. These measurements do not cover native FP8 execution.
