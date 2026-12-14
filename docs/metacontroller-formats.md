# Metacontroller Pillar D — wire & storage formats

**Controller status (2026-12-12):** the built-in **heuristic** policy is
the interim serving default (`--metacontroller on` without weights;
bundled SPLM checkpoints are opt-in via `LS_SPLM_BUNDLED=1`). The
learned SPLM/bandit head remains the Phase-2 goal and is under active
work — current live evidence does not yet support promoting it:
the historical GB10 run
reports divergent speculative sequences and a then-constant parity bit
in `coherence_findings`. Its speed ranking is **not** a lossless win.
Earlier mock-harness numbers (`../layer-splice/receipts/mock-metacontroller-ab.json`,
sleepUs workers) are [MOCK] and do not support serving claims.

`--metacontroller online` is an explicit experimental mode: a discounted
non-contextual bandit senses this box from live latency/acceptance symptoms and
persists only its bandit state through `--mc-state`. It does not change the
interim serving default. The historical CPU contention injection
measures drift under artificial load, not a win over native speculation.

Formats shared between splice-core (Zig), the offline trainer (Python),
the promotion gate (Python), and the startup component profiler (Zig).
Bump `version` on any layout change.

## 1. Trace episodes (`trace.zig` -> JSONL)

`splice-core/src/trace.zig` records one episode per steering step on the
serving path. `emit()` is zero-blocking: a single-producer ring (4096
fixed-size records) drained by a flusher thread; full ring drops the
episode and counts it — backpressure is never silent (`"dropped"` key
appears on the next emitted line).

JSONL, one object per line:

```json
{"f":[0.5,4,0.9,1.25,0.1,0.3,0.7,0.0],"action_id":3,"accepted":4,"offered":3,"matched":3,"step_ms":2.5,"parity_ok":1,"coherence_ok":1,"request":1}
```

| field | type | meaning |
|---|---|---|
| `f` | f32[8] | MetaFeatures vector (below) |
| `action_id` | u16 | executed action; in shadow mode the baseline earns the reward, not the hypothetical policy |
| `accepted` | u16 | tokens committed this step |
| `offered`, `matched` | u16 | current draft width and retained draft hits (legacy traces omit both) |
| `request` | u64 | JSONL only: one-based decode attempt within this trace; resets on a new process |
| `step_ms` | f32 | wall-clock step time |
| `parity_ok` | u8 | 1 = every candidate matched a serial greedy replay on the active target at the same prefix |
| `coherence_ok` | u8 | 1 = coherence probe passed |
| `dropped` | u64 | optional; episodes dropped since previous line |

Tracing requests logit gaps automatically and rewinds each round and replays its committed inputs one at a time.
This adds wall time only when tracing; `step_ms` excludes the diagnostic
replay. It detects batch/serial disagreements, not cross-engine equivalence.

Binary sink mode (`SinkFormat.bin`) writes raw 48-byte `Episode` records
(little-endian, padded, no request ordinal) instead of JSONL.
The door drains the trace before returning the final HTTP response. This
adds I/O only for trace collection, not for ordinary serving. Group JSONL
by `request`, not by counting tokens or appending external markers. A
retry starts a new attempt, and prefill-only requests have no decode rows.

### MetaFeatures layout (f[0..7])

| idx | name | source |
|---|---|---|
| 0 | ctx_len_norm | context length / 8192 |
| 1 | draft_k | PREVIOUS round's speculative width (lagged — current_k equals this round's executed action, which would leak the label into the bandit's state) |
| 2 | accept_rate | EMA acceptance rate |
| 3 | margin_mean | mean top-2 logit margin (live via `--send-logits` verify-gap records) |
| 4 | entropy | policy entropy estimate (live via `--send-logits`) |
| 5 | load | engine load factor 0..1 |
| 6 | drift_ratio | round-latency fast EMA / slow EMA (regime-shift symptom) |
| 7 | parity_fail_ema | EMA of low-margin verify-gap observations (divergence-risk proxy, threshold `PARITY_RISK_GAP=0.5`) |

The 8-feature SPLM and trace use the same snapshot taken before the action.
`telemetry.zig` projects it; `trace.zig` records it after the outcome.
Live wiring ([LIVE] GB10 llamacpp harness,
2026-12-12): f[3]/f[4] light up when the driver passes `--send-logits`
(the target worker's VERIFY records then carry per-position top1-top2
gaps); f[7] carries the margin-derived divergence-risk EMA; f[6] carries
`drift_ratio` from the online symptom tap. Earlier traces emitted
f[3],f[4],f[6],f[7] as 0 — a 4-of-8 feature slice — and f[1] as the
same-round action (label leak); episodes collected before this change need
offline relabeling (lag f[1] within each session).

## 2. Online bandit state (`--mc-state`)

`--metacontroller online` keeps a 16-arm discounted reward model in memory:
Only the executed arm discounts `rew[a]` and `cnt[a]` by `GAMMA=0.9`
before adding observed tok/s and one pull. Cold arms are sampled explicitly.
With `M = sum(cnt)` and `R` the largest nonnegative measured mean, the
bonus in tok/s is `0.08 R sqrt(log(1 + M) / max(1, cnt[a]))`. Changing
the throughput unit scales the entire score. Idle arms retain their mass.
Entering drift (>1.5) or recovering (<1.2) halves counts and rewards together
and allows one optimistic retry per arm at the incumbent rate. The retry
floor is transient. Coherence, KV pressure and anomaly clamps still apply.

Use a separate state path per running door and model. The door loads the
JSON at startup and atomically replaces it at startup, before each completed
response (including SSE termination), and on idle SIGTERM. If SIGTERM
interrupts a request, the last completed checkpoint remains valid. `drive`
saves on teardown. Example (arrays shown in full):

```json
{"version":1,"rounds":71,"rew":[68.093,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"cnt":[9.788,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]}
```

Arrays always contain 16 f32 entries. Missing or corrupt state is not an
error: the bandit cold-starts with exploration. The file contains no model,
prompt, token, hostname or hardware identity.

### Default-on per-box persistence

`splice serve` (and `splice up`, which drives it) enables persistence by
default whenever `--metacontroller online` is active: the online bandit
state, the component-router bandit state, and a cached hardware component
profile are read from and atomically rewritten under
`$SPLICE_STATE_DIR`, else `$XDG_STATE_HOME/neuralsplice`, else
`~/.local/state/neuralsplice`. Each artifact name carries a fingerprint of
the machine identity (`/etc/machine-id`, hostname+arch fallback) plus the
model and route identity, so one box serving several models keeps
independent bandits and a copied home directory cannot leak one machine's
priors onto another. Explicit `--mc-state` / `--router-state` /
`--component-profile` paths always win over the defaults.
`--no-persist-state` or `SPLICE_NO_PERSIST=1` disables the defaults; the
admission probe always runs against throwaway copies so measurement
traffic never trains the production bandits.

The component-router checkpoint (`--router-state`) stores, per component,
the bandit's `total_pulls`, the `current` arm index, and each registered
arm's `id`, `pulls`, discounted `reward_ema` and `healthy` flag:

```json
{"version":1,"components":[{"total_pulls":57,"current":1,"arms":[{"id":10,"pulls":30,"reward_ema":12.500000,"healthy":true},{"id":20,"pulls":27,"reward_ema":41.250000,"healthy":true}]}, ...]}
```

All six components are always present. Load validates version, per-component
arm count and arm ids; any mismatch leaves that component cold rather than
trusting a foreign route's priors. The file is written after each completed
request and on shutdown alongside the online bandit.

The Neural Conductor worker (`tier2-ane` `worker.py`) persists only its
advisory epoch to `conductor-<finger>.json` in the same state root —
fingerprinted by machine identity plus the compiled package contents, so
a retrained package never inherits another worker's epoch. The temporal
context frames, window step and hysteresis streak are deliberately *not*
persisted: they are per-request evidence (`TemporalContext` never spans
requests, and the streak re-arms on the first disjoint window), so a
restart cold-starts them exactly like a fresh process. It checkpoints
every 32 processed windows and on `close()`; `--state PATH` overrides
the location and `--no-persist-state` / `SPLICE_NO_PERSIST=1` opts out.
A missing, truncated or foreign-shaped file cold-starts.

## 3. Hardware component profile (`splice-core profile` -> JSON)

`splice-core profile` discovers executable `ls-worker-*` adapters in
`--engine-dir` and drives each compatible engine over LSP1. The first
successful profile goes to `--profile-out PATH`; others go to
`PATH.<engine>.json`, each by atomic rename. Supply an absolute engine
directory. Generic and Python workers need `--n-layers N` unless a preceding
llama.cpp worker reported the layer count. Failed probes are logged and
skipped; no successful engines is an error.

```json
{"version":1,"engine_name":"llamacpp","engine_path":"../ls-worker-llamacpp","model_id":"qwen3-0.6b-q8_0","components":{"attention":{"samples":5,"p50_us":6146.0,"p95_us":6374.0,"jitter":1.037,"mem_mib":2454.3}}}
```

`components` contains `prefill`, `attention`, `dense_ffn`,
`moe_shared`, `moe_routed`, `draft`, `sampler` and `decode`. Unsupported cuts keep
`samples: 0` rather than a fabricated value. `sampler` is currently derived
as `decode - attention - ffn` because llama.cpp rejects a zero-layer probe;
`--warmups` discards graph-warmup rounds before timing.

`--component-profile PATH` on `drive`/`serve` loads this file before online
steering and seeds only measured rewards into the online bandit: arm 0 gets
`1e6 / decode_p50_us` from measured full-token latency; draft-capable arms
get `1e6 / (draft_p50_us + decode_p50_us)`. The sampler residual is not a
token cost. Profiles without `decode` do not seed the online bandit.

For a measured llama.cpp GGUF, launch the same model on a second CPU worker:

```sh
splice-door serve --model "$GGUF" --metacontroller online \
  --component-profile profile.json --mc-state state.json --alt-target llamacpp-cpu
```

`--alt-target` selects a full `llamacpp` or `llamacpp-cpu` worker, not a draft
or a layer split. Both load the same GGUF, so the launcher hashes one empty-KV
descriptor through `xkv.swapgate` for the pair. Unknown layouts are rejected.
The profile seeds the online bandit only when cold and the primary's measured
F.2 components once at registration. `prefill` and `dense_ffn` select whole
workers independently for ingestion and decode. Switching to an arm with no
hash requires reset and full replay; continuous steps retain their own prefix.

With exactly one `llamacpp-cpu` target, the launcher identifies that arm and
passes the real context limit. At spill pressure the live BraidKV policy pins
decode to the healthy host arm. The driver catches up its prefix before
discarding the inactive worker's logical KV. `/v1/splice/stats` reports
`kv_host_steps` and `kv_evictions`. This does not free preallocated context
buffers. The llama.cpp pair supports whole-context RAM fallback, not per-layer
precision changes or SSD paging. Shadow mode does not apply spill decisions.

### Native serving floor (`splice-door serve`)

In `on` and `online` modes the launcher probes locally installed standalone
servers sequentially on loopback: `LS_LLAMA_SERVER_BIN` and `llama-server`
on PATH for GGUF, `mlx_lm.server` or `LS_MLX_LM_PY -m mlx_lm.server` for
MLX directories. Each GGUF executable is tried plain, with `--spec-type
ngram-simple`, and with `--spec-type draft-simple --model-draft ...`
when a GGUF draft is available. Unsupported variants are skipped.
`--dry-run` lists candidates without loading them.
On dense models `--spec-k 4` also requests an LSP1 target + draft trial
below the default size threshold if a compatible draft and VERIFY worker
are available. `--draft` alone supplies a candidate, not a forced split.
Memory-forced splits and MoE routing take precedence.
`splice-core profile-http --port PORT` runs one warmup and three greedy
16-token requests against `/v1/completions`. It reports text, completion
counts, wall microseconds and median microseconds per token, including
prefill and HTTP framing. These are not isolated decode rates.

A speculative variant must beat its own plain server, and the auto-routed
NeuralSplice plan on a private port must beat the fastest admitted native median.
Each comparison requires identical short text and counts, lower median
and total wall time, **and** lower wall time on a separate 128-token
`/v1/completions` prompt with identical nondegenerate IDs (>16 distinct).
If the native API omits IDs, an untimed `/completion` replay must reproduce
its exact text and supply IDs. This is replay evidence, not a capture of
the timed server's internal IDs. No proof means no promotion over plain.
Without a valid native measurement, the normal
NeuralSplice path stays active. Probes add startup time and do not train the
saved bandit. A winning NeuralSplice plan also checks completed requests in
windows of at least 16 output tokens. On a tie or slowdown it drains
admitted requests and exits with status 75 for the supervisor to switch.

Direct mode replaces the launcher with the native server on the public
port, with no per-request proxy or worker. A live switch requires a model
reload; clients may need to retry during the transition. Measurements are
workload-specific, not a bound on future latency. Direct mode provides
the native API, not NeuralSplice-only fields, stats, or sampling restrictions.
Use `--splice-only` to require those. Explicit tokenizer overrides,
`--no-tokenizer`, tracing, `--tier2-shm`, `off` and `shadow` also retain
the NeuralSplice door. See [Neural Conductor setup](../layer-splice/tier2-ane/README.md)
for the optional external worker. A step here is a decode decision, not
necessarily one token. A veto selects ordinary K=0 fallback, including
Neural Reflex's usual recovery probes; expiry does not rewind policy history.

## 4. SPLM checkpoint (`metacontroller_train.py` -> `splm.zig`)

Versioned flat weight blob for the 2-layer reward MLP. Forward pass:
`h = relu(W1 x + b1); y = W2 h + b2`. For one-hot reward heads, compute
the shared feature dot product once per hidden unit and add the selected
action column before ReLU. The ReleaseFast test budgets 5 µs per decision
(median of five batch means); use `splice-core meta-bench --meta-weights
FILE` to measure the actual checkpoint on the deployment host.

Header (little-endian, 40 bytes):

```c
struct SplmHeader {          /* SPLM v1 */
    char     magic[4];       /* "SPLM" */
    uint32_t version;        /* = 1 */
    uint32_t in_dim;         /* features + one-hot action slots */
    uint32_t hidden_dim;
    uint32_t out_dim;        /* 1 = reward score */
    uint32_t dtype;          /* 0 = f32, 1 = f16 weights on disk */
    uint32_t raw_feat_dim;   /* leading inputs normalized; 0 = none */
    uint32_t flags;          /* bit0: norm block appended;
                               bit1: reserved carries action_mask */
    uint32_t header_size;    /* = 40 */
    uint32_t reserved;       /* flags bit1: oracle-covered action bitmask
                               (bit a = action a had >=1 training episode);
                               = 0 when bit1 clear */
};
/* then: W1[hidden*in] | b1[hidden] | W2[out*hidden] | b2[out], row-major,
   dtype-sized. If flags&1: mean[raw_feat_dim] f32 | std[raw_feat_dim] f32. */
```

The Zig consumer (`splm.zig`) decodes to f32 at load and applies
normalization to the first `raw_feat_dim` inputs — no sidecar data needed
at serve time.

**Action coverage mask (flags bit1).** `metacontroller_train.py` stamps the
bitmask of actions that had at least one training episode into `reserved`.
At serve time `decideFromSplm` confines argmax to covered actions — an
uncovered action is pure extrapolation and never selectable (the Gap-1
measured failure: the learned arm picked uncovered {2,5,8,14,15} and lost
to static heuristics). Blobs without bit1 keep every action scoreable
(back-compat). A mask of 0 skips every action and the decision stays the
monolith default — fail-closed to the always-lossless arm. The mask check
is one AND per action: nanoseconds inside the same argmax loop, so the
async Tier-2 scoring cadence is unchanged.

### Paired lookup-depth training

`python3 layer-splice/tools/metacontroller_paired.py dev.jsonl --out lookup.splm`
fits a direct 9 → 18 → 9 head. Use `--metacontroller on --meta-weights lookup.splm`
on the same hardware and model. Actions 0 through 8 mean **lookup** depths,
even if a model drafter is attached. The ninth input is true when the current
three-token suffix occurred earlier in the last 8192 prompt and committed
tokens. No prompt label, reference continuation or future timing is an input.
The separate 9 → 14 layout reserves depths 1 through 8 for model proposals
and action 13 for lookup; unavailable model actions are masked.

Record one JSON object per request and forced depth, with `split: "dev"`,
the same `request_id` across arms, integer `arm` (0 through 8), `input_ids`,
`token_ids` (including the prefill prediction), and `episodes` from that request.
Capture at request boundaries, not by guessing episode counts. The trainer
replays the lookup against the committed prefix and checks step positions,
accepted IDs and the full greedy stream against K0. It rejects truncations,
rewinds and drops. Monolith vetoes and incoherent windows earn no speculative
credit. Each label compares the step time with K0's cost for the same retained
tokens. This is a development objective, not an end-to-end timing result.
Disable tracing for held-out wall-clock measurements.

## 5. Promotion gate (`metacontroller_gate.py`)

Three locks, all required (NousResearch/proof-finder pattern):

1. **Harness lock** — every file in `{"harness": {path: sha256}}`
   matches its recorded SHA-256.
2. **Parity lock** — Phase-1 report: 100% `bit_exact: true`, zero
   tolerated misses.
3. **ABBA lock** — `steered_tok_s` strictly greater than BOTH
   `static_k_tok_s` and `unsteered_tok_s` from the matched ABBA run.

Promotion copies the checkpoint and writes `<dest>.receipt.json` with the
verdict, checkpoint SHA-256, and per-lock details.
