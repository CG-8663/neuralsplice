# draft-mtp managed decode on the RTX 5060 Ti: lossless, but a measured loss (0.866x)

Qwen4-35B-A3B `IQ2X-mix` GGUF (carries the model's own NextN head, `nextn_predict_layers = 1`),
llama.cpp `fb8774a7` + `llama-cuda-verify.patch`, CUDA 5060 Ti, `--draft-spec draft-mtp`, SPEC_K=3, one
coding prompt (`pcode-1`, 192 decode tokens). Strict gate: raw token IDs equal to the first stock
llama-server pass.

| | tok/s |
|---|---:|
| stock llama-server | 96.74 |
| plain worker (A) | 93.07 |
| managed, MTP drafter (B) | 80.60 (**0.866x** plain, 0.833x stock) |

Parity: **5/5 legs token-identical** (`receipt.json`). One prompt: a feasibility run, not a pooled panel.

## Why it is slower

- Drafts are offered in only 40 of 146 rounds; 45 of 120 offered tokens were accepted (37%);
  `accept_len` 0.308 (ngram-simple reaches 0.425 on this prompt).
- Drafting costs ~2.2 ms per token (264 ms over the leg): the head runs its own 248k-vocab lm_head
  (a Q5_K GEMV of ~0.8 ms) on top of its layer, against a 10.4 ms plain step.
- The head is quantized with the rest of the 2-bit mix; whether a higher-precision head would accept
  more is untested (needs the original weights).

## Three worker fixes this needed (all gated on `draft-mtp`; other arms unchanged)

The MTP tap reads the final hidden row of every prompt token, so the prefill must output every row.
1. `prompt_all_rows` is true when `draft-mtp` is on (llama refuses a last-row-only prefill with the tap).
2. `n_outputs_max_per_seq` covers a whole prefill ubatch instead of the 4 verify rows.
3. The patched llama reads `LS_Q4_SPLIT_VERIFY` on every decode and treats an all-rows-output batch as a
   split-VERIFY ring submit; the 74-row prompt then returned a wrong last row (first token EOG, 248044
   instead of 760, zero rounds). The worker now sets the flag to `0` for non-verify submits and `1` for
   verify submits when MTP is on. The last prompt row is also indexed explicitly (`end - base - 1`)
   instead of `-1`.
The drafter-admission check also reports which probe shape differs when it refuses.

Without these the same run failed closed: admission refused ("drafter changes the target's logits"),
then, with only fix 1, the first token was wrong and the parity gate failed.
