# Thesis lock: neuralsplice.tex non-negotiables

Joshua, 2026-12-17 (#13851-3, #13857). These four invariants are permanent.
`scripts/sync_paper_tables.py` enforces them in both sync and `--check`
mode; `scripts/check_thesis_lock.py` runs them standalone.

## 1. Single-device framing

The paper is about ONE machine: a workstation, laptop or desktop with
heterogeneous compute units (GPU, CPU, ANE/NPU) and multiple specialized
local engines composed together. The abstract and the introduction lead
with that device. Multi-device, LAN or cluster composition is at most a
one-sentence future extension, never the framing and never the hook.

## 2. Named systems in abstract and introduction

The abstract and the opening of Section 1 name the systems, never generic
paraphrases: **Neural Reflex** (Tier-1 depth control), **Neural
Conductor** (Tier-2 advisory), **engine composition**, **xkv-bridge**
(state bridge), **OECP-1** (Open Engine Composition Protocol). Not "a CPU
controller", not "an asynchronous neural advisory".

## 3. Abstract length

The abstract is 140-165 words, hard cap 180.

## 4. No losing-cell honesty porn up front

The abstract, the introduction and the headline summary table
(`tab:summary`) present winning compositions only. Cells that lose to
their control stay measured and stay exact, but they live in the routing
ablation (`sec:routing-ablation`, `tab:routing`) and their own detailed
tables, not in the lead. No "loses to", "slower than", "stay empty"
framing in the abstract or introduction.
