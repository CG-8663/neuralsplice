# Quarantined receipts

`realbench-specsplit.json` + `realbench-raw/` (landed via #121,
"2.02x lossless specsplit") were quarantined by the cold zero-context
audit (P0 #6, e55a01fc):

- zero raw decoded text saved for any of the 30 prompts — the parity
  claim is unverifiable
- 0/30 SHA parity vs the CUDA llama-server reference
- prose-4 collapsed to 13 unique tokens; gsm8k-3 into a 6-token
  repetition loop
- `splice-mono.json` mislabels an 18.67 tok/s run as monolith

Files are retained for forensics only. They must not be cited as
evidence that specsplit beats standalone `llama-server --model-draft`.
A replacement receipt requires raw text saved per prompt and
exact-equal-length SHA parity against the reference server.

## Superseded results

Both gate-*-promoted summaries lack raw trials. Original verdict fields are retained for provenance only, not promotion. Both MLX parity rows used a 32-token counter, not real prompts. The oMLX-labelled row ran the MLX worker, not oMLX.
