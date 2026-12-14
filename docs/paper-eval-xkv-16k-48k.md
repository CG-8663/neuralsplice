# Draft: XKV-Bridge same-host evaluation table (16K / 48K)

For the NeuralSplice 1.0 paper Evaluation section (`paper/neuralsplice.tex`,
inside the `BEGIN/END RECEIPT TABLES` block). Source receipt:
`xkv-bridge/receipts/2026-12-14-w7p-real-pair-qualification.md` in
joshuaswarren/neuralsplice, commits `6baaaca` (qualification) and `5e20a91`
(wAX logit-level tie-flip resolution), branch `w7P/prefix-residency-16k-64k`.
The receipt file is not yet synced into this repository; `verified_receipts.json`
needs an entry once it lands.

## Proposed LaTeX

```latex
\begin{table}[t]
\centering\small
\begin{tabular}{@{}lrrrl@{}}
\toprule
Prompt & Remote s & Local s & Speedup & Token parity \\
\midrule
16K & 10.26 & 45.23 & 4.4x & exact, 24/24 \\
48K & 41.60 & 251.13 & 6.0x & one tie-flip$^{\dagger}$ \\
64K & \multicolumn{4}{l}{remote 45.9 s; local control unmeasurable$^{\dagger\dagger}$} \\
\bottomrule
\end{tabular}
\caption{XKV-Bridge same-host qualification: llama.cpp CUDA prefill streamed
over loopback XKV into mlx-omarchy GPU decode, against MLX local prefill +
decode, Qwen3-0.6B bf16 on one RTX 5060 Ti 16GB (jw16). Remote and local are
total buffered wall seconds for a prompt plus 24 greedy tokens; speedup is
local/remote. $^{\dagger}$48K: token IDs equal except one greedy step at
decode index 4, where the local run sat on an exact 0.0 logit tie over an
identical top-5 candidate set and the remote run broke it by 0.039 logits;
streams resynchronized at step 5. The KV payload itself verified lossless.
$^{\dagger\dagger}$64K: the remote bridge path completes end-to-end
(45.9 s) once host-side pinned-memory registration is disabled
(GGML_CUDA_NO_PINNED=1; the earlier OOM was registration, not capacity).
The local MLX reference cannot import the 64K KV on this host (driver
device-memory window), so no matched speedup ratio exists at this size.}
\label{tab:xkv-samehost}
\end{table}
```

## Evidence notes for reviewers

- Both rows are medians-of-runs style single measurements on one card, one
  model, one prompt family; the paper's own evaluation preamble asks for
  paired repeats and dispersion, so this table is a qualification receipt,
  not yet a headline claim. If it stays, label it secondary like
  `tab:xkv`.
- 48K honesty: `tokens_equal=false` in the raw sweep. wAX's instrumented
  rerun (`jw16:~/scratch/wAX-xkv/RESULT-48k.json`) showed the only
  divergence is a decode step where local top-1/top-2 tied at exactly 0.0
  and remote preferred top-1 by 0.039 logits over the same top-5 set —
  borderline numerics, resync next step. Under the paper's strict
  bit-exact gate this row is NOT exact; under a "lossless transport,
  greedy-stable" reading it is. The draft keeps the dagger rather than
  claiming exact.
- Stage split at 48K (remote): prefill 11.72 s, export 14.35 s, wire
  1.37 s, import 3.09 s, decode-first 11.07 s; KV payload 5.5 GB over
  loopback. Export dominates; wire is cheap same-host.
- Scaling context: MLX local prefill grew ~quadratic on this card
  (41.1 s @16K -> 241.1 s @48K), which is where the widening speedup
  comes from.
- Corroborating two-machine receipt (same repo, same file): jw16 CUDA
  prefill -> wired LAN -> macstudio M1 Ultra MLX decode is token-exact at
  4K and 16K but records an honest economic refusal — transport exceeds
  local prefill for the 0.6B class, so no speedup is claimed there.
- NOT CHECKED: the raw `RESULT-48k.json` lives on jw16 scratch, not in
  the repo; the receipt quotes its numbers. If the paper needs the raw
  logit dump as an artifact, it must be copied into the receipt directory
  first.
