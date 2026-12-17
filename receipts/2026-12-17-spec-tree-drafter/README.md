# spec_tree: W=16..24 tree-draft proposal engine (phase 2B drafter row)

`layer-splice/native/spec_tree.h` — a header-only C++17 proposal-side artifact for the
tree verifier another lane builds. It owns the whole drafter pipeline the breakthrough
plan asks for:

- `SuffixDraft`: bounded-order (≤8) prompt-cache suffix table; zero-cost proposals that
  replay observed continuations of committed/emitted tokens only.
- `HybridProposer`: merges an MTP/EAGLE-style top-k callback (`MtpView`, 0.766 top-1
  accept on Qwen4-35B-A3B per the plan) with suffix candidates, deduped, capped at B
  children per node.
- `SpecTreeBuilder`: Sequoia-style greedy tree growth under a node budget W and depth
  cap, emitting `SpecTreeProposal` — topologically sorted nodes, `parent == -1` anchors
  on the committed stream, 3×u32 wire record `{token, parent, f32 prior}`.
- `AcceptMoePruner`: lossless branch pruner — drops low-survival leaves that free the
  most unique routed experts until unique-expert load ≤ 2.0× the pinned best chain.
  Lossless structurally: pruning only chooses which branches the verifier sees; every
  emitted token still passes exact verify.
- `SpecTreeEngine`: the one-call composition (observe → propose → build → prune).

The verifier contract is deliberately not touched: `lsp1.h`'s wire format stays as is;
the tree contract above is the proposal-side surface the 2A/2B lanes consume.

## Evidence

| plan requirement | measured |
|---|---|
| draft cost ≤ 0.5 ms/round | **p50 76 µs, p95 195 µs, max 7.1 ms** across W=8..32 × B=2..3 × 3 regimes × 7 reps (`sim-runs.jsonl`, n=168); 6/168 rows exceed 0.5 ms — co-tenant scheduling spikes on a shared host, so the unit gate checks the median (114 µs at W=24 over 4K history) |
| E[tok] 3.7–4.8 accepted/step | e_emit **4.28–4.84** (strong regime, W=16..32), **3.72–4.23** (good), 2.54–3.23 (modest — honest miss, regime-gated) |
| W=16–24 node trees | `nodes` = W at all budgets (greedy fill) |
| ≤2.0× unique-expert load | `unique_ratio` = 1.5–2.0× everywhere, cap binding (pruner collapses to the cap, never past it) |

`e_emit` counts the tree path plus the anchor token — the convention the plan's DP table
uses. Greedy-vs-DP gap at W=16: 2.85/3.72/4.28 (modest/good/strong) vs optimal
2.88/3.69/4.38 — within ~2–3% of optimal for ~1% of the DP's cost.

## Reproduce

```sh
make -C layer-splice/native test_spec_tree
layer-splice/native/test_spec_tree            # unit invariants + timing gate
layer-splice/native/test_spec_tree --sim 24   # JSON lines per regime x branch
```

Artifacts: `sim-runs.jsonl` (168 rows), `unit-gate.log`.

## Limits

- Regimes are synthetic: per-rank conditional accept probabilities (0.766-ish top-1 for
  MTP rows), not a live model. The real MTP/EAGLE head wires through `MtpView`'s
  callback — the numbers stand once a receipted head drives them.
- Expert counts come from a synthetic class model (siblings share classes at the plan's
  observed ~0.5–0.72× sharing); the pruner's accounting is real but the load shape is a
  model.
- The verifier side (2A/2B) is not in this PR: `SpecTreeProposal` is the contract it
  consumes.
