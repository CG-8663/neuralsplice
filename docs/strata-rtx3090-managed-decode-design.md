# RTX 3090 Strata managed-decode integration — findings + design (Joshua #12956 item 2)

Status: DESIGN + INTERFACE AUDIT. No GB10/RTX host was reachable from this
container during the audit; every claim below is grounded in named files.
Hardware numbers (offered/accepted rates, tok/s) stay fail-closed until a CUDA
host runs them — the existing `test_strata_cuda_live.py` gate is the vehicle.

## 1. What Strata actually exposes (interface audit, from NEURALSPLICE main)

- Engine: `Niko1221/Strata` (MIT), qwen4exp family, CUDA; composer
  `recommend.py:189` installs it manually, `discovery.py:62` expects port 8200.
- Worker: `layer-splice/native/ls_worker_strata.cpp` (638 lines) + header
  `ls_strata_worker.h` — the LSP1 record loop is engine-free (`Eng` concept:
  `run/commit/copy_logits/disp_failed` + hand-off rows).
- **What works today, unpatched** (`--capabilities` block, worker :120-136):
  layer_range, embed, lm_head, sample, routed_experts (CPU ExpertPool —
  correct, not fast), draft/verify via stock `Verifier::set_stage`
  (--first/--last autoregression; per-row argmax record), commit_trim within
  the last verify window.
- **What needs the intent patch** (`strata-ls-porting.txt`, -DHAVE_STRATA_LS):
  attn/mlp/shared_expert/routed_experts/norm_tail component parts, hop,
  kv_export/kv_import (QSA layers only; GDN layers legitimately return <=0).
- Parity state: `../layer-splice/receipts/strata-parity.json` — 16/16 token-identical 2-stage
  split (0:20→20:40) vs full 0:40 on GB10, teacher-forced sequential replay.
  Wire D = `handoff_floats(g)` = hc*n_embd+n_embd+hc = 10244 (gated residual
  [R|bo|inj], NOT n_embd).
- MTP: ENGINE-MATRIX :33-36 — "a single embedded NextN head enables a native
  draft-mtp startup trial… A prediction head alone is not a decoder." Row 8
  lists draft/verify as present. So the RTX 3090 integration has TWO candidate
  spec paths: (a) in-engine NextN MTP head (MTPLX-shaped: same cache, no trim
  seam needed), (b) the LSP1 external-draft path through the worker loop.

## 2. Wiktor's diagnosis, confirmed

`splice-engine-door` in front of Strata is mode=http-proxy — a model-ID router
over plain HTTP (engine_door.zig). Zero spec-decode crosses it; the spec
counters were absent entirely (PR #74 now makes that honest on the wire and in
the startup log). The acceleration claim lived nowhere. `ls_worker_strata.cpp`
is the experimental CPU-expert layer-split proof — it never touched Wiktor's
serving path.

## 3. Design: managed-decode on RTX 3090 (experts stay on GPU, Q8 engrams + vision + concurrency preserved)

### 3.1 Deployment shape

    splice serve --managed STRATA_PACK
      door:  splice-core door.zig (mode=managed-decode — PR #74 labels it)
      worker: ls-worker-strata resident in the door's session (respawn path
              already exists: door.zig cfg.worker_cmd/respawn_wait_s)
      engine: Strata CUDA engine (compute) + GPU-resident ExpertPool

The door already carries everything the metacontroller needs (telemetry ring,
spec counters, parity probes, latency p50/p95, savings) — door.zig:1027-1085.
The new work is the **worker↔engine contract for draft/verify**, not the door.

### 3.2 Spec path choice (decision)

Primary: **(a) in-engine NextN MTP head**, MTPLX-shaped
(docs/mtplx-mtp-note.md). Reasons, each grounded:
- Qwen4exp's hybrid (GDN + QSA) KV is non-trimmable across the recurring
  state — MTPLX's "drafter IS the target" removes the foreign-cache trim
  problem entirely (mtplx note §1).
- ENGINE-MATRIX :33-36 already scopes the head as a "native draft-mtp startup
  trial subject to the same greedy parity and timing gates".
- External-draft (b) would route drafts through lsp1 and force the trim seam
  the intent patch only partially provides (`strata_ls_seq_rm` may refuse
  trims crossing >1 committed window — porting.txt §2).

Secondary (kept, not built first): (b) as the fallback when a pack lacks the
NextN tensor — the worker's draft/verify caps are already declared.

### 3.3 RTX 3090 specifics (constraints honored)

- **Experts on GPU**: today's worker serves routed experts from a CPU
  ExpertPool (worker :32-33: "correct, not fast"). On 3090 (24 GB), the
  Qwen4exp-35B PLE table must be sharded: dense trunk + QSA/GDN + shared
  expert + hot routed experts on GPU, cold routed experts paged GPU↔host by
  the same doorbell pool Strata already runs — the pool interface
  (`strata/kernels/cpu/pool.hpp`, `expert_source.hpp`) is the seam. The
  `routed_experts` capability stays honestly "CPU pool" in the manifest until
  the GPU pool path passes parity, then flips to "GPU (hot) / CPU (cold)".
- **Q8 engrams preserved**: nothing in the design touches quantization of the
  trunk; the engram/KV path is engine-internal. The lsp1 wire stays fp32
  hidden / bf16 KV exactly as receipted.
- **Vision + concurrency**: vision towers and the batched verify windows are
  engine-side; the door is per-request stateless, and Strata's window graphs
  already batch (`--batch` 8 slots; handoff rows per group, verify.hpp
  `set_handoff_rows`). Managed-decode adds one draft width k per step — no
  second session, no second model.
- **Counters**: door.zig already exposes `spec.offered/accepted/accept_rate`
  and per-engine `native_equiv_us/saved_us` (Joshua #12286 contract). Managed
  mode feeds these from the worker's verify records — real numbers, no
  proxy-style zeros.

### 3.4 Prototype plan (each step independently gated)

1. **Probe (no code)**: on the RTX host, `ls-worker-strata --capabilities`
   + `test_strata_cuda_live.py` protocol legs — confirm pack has the NextN
   head tensor; record n_vocab/wire_d/geometry. Fail-closed if absent.
2. **Wiring (engine, ~1 patch file)**: expose the MTP head's k proposals per
   step next to `Verifier::set_stage` autoregression — MTPLX's
   `_sample_mtp_k1_draft` shape (propose k, verify one batched forward,
   commit prefix). Follow `strata-ls-porting.txt` conventions: named free
   functions, friend accessors, refuse-don't-guess.
3. **Worker loop**: extend `ls_strata_worker.h`'s `Eng` concept with
   `draft(int k, int32_t* out) -> n_proposed` and make verify consume the
   offered/accepted pair into the LSP1 record the door's counters read.
   Lossless rule stays: greedy verify, ties keep lowest index
   (`argmax_f32` is already the pinned tie-break).
4. **Gate**: extend `test_strata_cuda_live.py` with a managed-decode leg:
   full monolith arm vs MTP-managed arm, raw IDs bit-exact (24/24 like
   frozen5), offered/accepted counters >0 and consistent
   (accepted ≤ offered, accepted = emitted-tokens − 1 per step), wall-clock
   vs native baseline. Fail-closed on any env absence.
5. **Manifest + docs**: flip ENGINE-MATRIX row 8 draft/verify from
   "supported (autoregression)" to the real MTP path with the receipt;
   CAPABILITY-COVERAGE + `--capabilities` output updated in the same PR.

### 3.5 Explicit non-goals / risks

- No upstream Strata PR (upstream stays read-only, per lane constraint).
- CPU-expert pool remains the fallback if GPU paging of PLE experts misses
  parity — correctness beats speed, per the lossless bar.
- `strata_ls_seq_rm`'s window-bounded trim limit does not affect the MTP path
  (no foreign cache), but DOES bound any future external-draft path — noted
  so nobody re-derives it.
- Single-prompt parity is not cross-prompt parity (ENGINE-MATRIX :20-24
  warning stands): the live gate must run multi-prompt, not just the
  receipted one.
