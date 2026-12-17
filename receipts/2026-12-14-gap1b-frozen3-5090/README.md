# GAP-1B frozen3 — resident plain-tax + consolidated #239 stack on RTX 5090

Timed evidence for the consolidated `fb8774a` + PR #239 (`llama-ls-partial.patch` +
`llama-cuda-verify.patch`) + `after239.diff` + NEURAL_REFLEX stack, sealed-prompt
palindromic evaluation (frozen3). Single CloudRift RTX 5090 window
(`1329c544-f78d-11f1-b45b-ab11af85887a`, `rtx59-7-48-750-xam.1`, $0.89/hr),
07:07-08:35 UTC 2026-12-14, billed 2642 s (~$0.65) under the $15 Main cap.
VM working storage wiped, instance confirmed Inactive.

agent independently re-scored 480/480 raw token arrays exact (`eval3.py`,
`hcg1qa/strategy/resident/scored.json`).

## Build

- Source: clean `fb8774a` tarball pulled on the VM, plus #239 patches
  (PARTIAL-OK / CUDA-OK), plus `after239.diff` (d1bb4f67 — adds
  `common_speculative_needs_kv()`, `bypass_draft_kv` slot flag, server-context
  draft-KV skip for non-DFlash arms when `cache_prompt=false`), plus
  `reflex_price.h` / `reflex_strategy.h` in `NEURAL_REFLEX_DIR`.
- libllama `63448c9989660f4e`, libggml-cuda `0ac7dd33b5ee1d7d`,
  llama-server `e8203094e3e75645`.
- `test_cuda_verify` (the #239-staged header): **176/176 rows bit-identical**
  for both `--ngram8` and `--resident` under `LS_CUDA_VERIFY=1
  LS_Q4_SPLIT_VERIFY=1`, `-np 1`.
- Models sha-verified: qwen4-35b-a3b-iq3xxs shards `baf836c6` / `419b9385`,
  matching.gguf dflash `6105d544`. EOG-fixed splice-core `a4367ba9`.

## DEV controls (separate file, prior to seal)

120 rows, all three forced arms bit-identical to the pins-off native baseline
(`LS_CUDA_VERIFY=0` explicit — #239 defaults verification ON when unset).
Bypass invariant exact: plain/ngram skip draft KV 31/31 each, DFlash 0 bypass
(draft KV retained). ngram8 754 proposed / 548 accepted; dflash 4980 / 1926.

## frozen3 sealed panel — scored result

- Prompts: `frozen3-prompts.json`, sha256
  `39c2160983d48ca5a8aed062eed85beda699a5464388b93f38eb8191b82865f1`
  (12 untouched domains, sealed before scoring; no previews exchanged).
- Panel: 10 arms x 2 mirrored legs = 20 legs, 12 prompts/leg, fwd+rev per leg,
  strict 128 tokens, `cache_prompt=false`, warmup excluded from rows.
- Scored rows: `frozen3.json`, sha256
  `93724f070fcf9afd042fd8023b2afadaaecebb85ce96fddb543f3a562a694303`, 480 rows,
  zero error rows.
- Per-leg server config: `manifests/leg{0..19}-<arm>-manifest.json` (argv +
  env + lib shas), driver `frozen3.py` (paths sanitized to `NSBENCH`).

Leg order (palindromic): 0 natorig, 1 fplain, 2 ngram8, 3 dflash, 4 k0,
5 learned, 6 dfdrop, 7 combined, 8 f1res, 9 f2res, 10 f2res, 11 f1res,
12 combined, 13 dfdrop, 14 learned, 15 k0, 16 dflash, 17 ngram8, 18 fplain,
19 natorig.

| arm | == natorig | mirror-self |
|-----|-----------|-------------|
| all 10 arms | **48/48** | **24/24** |

### Routing (agent corrected counts, warmup lines excluded)

- `learned` (sealed `resident-dev.splm` 3b6f4eb0, `LS_REFLEX_PLAIN_US` unset):
  **44 DFlash2 + 4 plain**.
- `combined` (sealed + `LS_REFLEX_PLAIN_US=4993`): **48 DFlash2** — the 4 plain
  requests upgraded by the price input (intentional online arm behavior).
- `dfdrop` (force-2 + PLAIN_US=4993): 48 DFlash2.
- ngram picks appear only in warmup lines (not in scored rows).
- Forced `fplain`/`f1res`/`f2res` 100% pinned.

## Corrections vs interim report (agent re-score)

- `text_nonempty=bool(ids)` records token-array presence only; it is **not**
  text evidence. **Text gate: UNVERIFIED** — the panel scored token IDs, not
  emitted text.
- **No EOG in the scored panel**: all rows finish `length` at the 128-token
  cap; terminal-EOG behavior was verified only in the separate k0 diagnostic.
- **No external load injection** is visible in this panel.
- **No promotion** claimed for the resident door or learned policy.

## k0 worker failure chain (preserved, not scored)

- The staged worker source was **pre-#223** (`snap_ids` snapshot path,
  `seq_rm` commit without history/rewind). Deterministic crash
  `ls-worker-llamacpp: commit seq_rm failed` at the 4th managed request
  (`load_bursts`, ~200 cells) on BOTH the original binary and a rebuild vs
  build239 (`a762a1fc`) — crash signature lived in the stage0 worker log on
  the VM (wiped); the hang + manifests are preserved here.
- agent root-caused and staged current post-#223 sources; rebuilt worker
  `6d6eab447d8621fd` carries `cannot replay imported prefix`
  (`-DHAVE_LLAMA_STATE_SEQ`). Separate both-directions diagnostic:
  **12/12** requests clean through the crash point.
- Scored k0 legs 4 and 15 in `frozen3rep` ran the fixed worker
  (`NSBENCH/worker/ls-worker-llamacpp` per leg manifests) — 48/48 exact.
- `failed-attempts/attempt1-oldworker/`: 96 rows legs 0-3 on the stale worker
  plus the hung leg4. `failed-attempts/attempt2-legs0-4/`: same on the first
  stale-source rebuild (`a762a1fc`), including the driver-killing timeout.

## Known limits

- Panels scored token arrays at `finish=length`; text output and EOG emission
  were not part of the scored surface.
- The managed k0 arm ran through splice-core `a4367ba9` (EOG-emit fix) with
  `return_tokens:true`; its `usage`/text path was not asserted.
- `natorig` required explicit `LS_CUDA_VERIFY=0`; the unset natorig capture is
  preserved in the DEV dir as a separate labeled population.
