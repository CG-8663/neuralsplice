# 48K same-host parity audit: verified greedy tie flip, not a transport error (2026-12-14, agent)

Reproduces and classifies the `tokens_equal=false` caveat recorded in agent's
same-host qualification receipt (`2026-12-14-agent-real-pair-qualification.md`,
PR #3 branch) on the m1max-host loopback pair (llama.cpp CUDA prefill -> XKV f16 ->
mlx-omarchy CUDA decode, RTX 5060 Ti 16GB, Qwen3-0.6B bf16 matched pair,
content hash `6d04e0dd…6543c`).

## Setup (m1max-host-linux)

- Prefill node: `xkv_llama_tool_cuda serve` (hc-v7 build against
  `~/llama-cpp-ergo/build-sm120`) via `LlamaServe`, env
  `LD_LIBRARY_PATH=~/llama-cpp-ergo/build-sm120/bin XKV_NCTX=49152
  XKV_NUBATCH=1024 XKV_NGL=99 XKV_THREADS=8`, bound `127.0.0.1:47621`.
- Decode: `MlxDecoder.load(HF_DIR, "float16")` in the lane venv
  (mlx-lm 0.32.2, mlx gpu), `node.run_remote` then `node.run_local`,
  `PYTHONPATH` at the xkv worktree (xkv @ `68920ea`).
- Prompts: agent's `agent-prompt{16k,48k}.u32` — `numpy.default_rng(7)`
  uniform ids; the 16K prompt is an exact prefix of the 48K one. n_gen=24.

## Results

| prompt | remote total | local total | win | tokens_equal | audit |
|---|---|---|---|---|---|
| 16,384 | 9.24 s | 28.55 s | 3.1x | true | first_difference=null |
| 48,000 | 32.28 s | 245.72 s | 7.6x | false | first_difference=4, tie_flip=true, min_margin=0.0, resync_at=5 |

At 48K the first four generated tokens are identical; index 4 is the only
mismatch (remote `76325`, local `14731`), and from index 5 the sequences are
identical again. `local_margins[4] = 0.0` — an exact top-1/top-2 tie in the
local engine's own f16 logits; `remote_margins[4] = 0.039`. Both engines were
effectively indifferent at that step; accumulated CUDA-vs-MLX prefill numerics
in the imported f16 KV decided it. Every other margin on both sides is
0.03–0.56 logits (random-token prompt), so ties are expected somewhere in 24
greedy steps; 16K happened to draw none.

## Why this is not a transport bug

- The wire is CRC32-verified per frame (`xkv/wire.py`, `xkv/transport.py`);
  `prompt_ids_equal`, `recurrent_ok` and `clocks_consistent` held in the
  original run and the fetch path raises on any mismatch.
- `xkv.node.parity_audit` on the captured run returns
  `{tokens_equal: false, first_difference: 4, tie_flip: true,
  min_margin: 0.0, resync_at: 5}` — a single verified near-tie flip with
  immediate resynchronization, the same class of event the Milestone-3
  receipt already discloses ("every mismatch is at a near-tie").
- A layout, rope, position or dtype bug would corrupt the KV for all 48K
  positions and diverge immediately and irrecoverably; instead 23/24 tokens
  match and the lone flip sits exactly on a zero-margin tie.

## Change

- `xkv/node.py`: `first_difference` and `parity_audit(a, b, eps=0.25)`.
  `tokens_equal` stays literal; `tie_flip` requires the smallest available
  margin at the first difference to be below `TIE_EPS` (the
  `--fragile-eps` default of `tests/cross_engine/parity.py`). Missing
  margins never claim a tie.
- `tools/xkv_disagg.py`: each remote run now records `first_difference`,
  `tie_flip`, `min_margin`, `resync_at`; summary rows add
  `{kind}_tie_flip_runs` beside `{kind}_token_exact_runs`.
- `tests/unit/test_parity_audit.py`: equal, length-mismatch, zero-margin
  flip with resync, large-margin divergence, epsilon boundary, missing
  margins, and the prefill-token `None` margin case.
- README documents the audit next to the `margins` contract.

Bit-exact greedy tokens across two different prefill numerics stacks cannot
be guaranteed at any length; the honest strict claim is literal equality
plus a verified-tie classification, which is what the gate now reports.
