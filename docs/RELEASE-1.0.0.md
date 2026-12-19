# NeuralSplice 1.0.0 release checklist

This document records the v1.0.0 release preparation. It does **not** flip
repository visibility — that is a separate, explicit step after the release
PR lands and CI is green.

## Done in the release PR

- [x] Version bump `0.1.0` → `1.0.0` in all five Python packages
      (`composer`, `layer-splice`, `spec-fabric`, `xkv-bridge`, `oecp`),
      `hccomposer.__version__`, and the bare-worker Cargo manifests.
- [x] Privacy scrub of tracked files for public release: internal lane
      tokens, lab hostnames and aliases, broker ticket references, and
      Unix usernames replaced with neutral labels across tracked text;
      lane-prefixed receipt directories and files renamed to `agent-*`.
      Zero remaining hits verified by token scan.
- [x] `paper/verified_receipts.json` pins updated: renamed paths and
    recomputed SHA-256 for the pinned files whose bytes changed.
- [x] `paper/ablations.json` regenerated (`pins_sha256` refreshed).
- [x] `tools/test_launch_hygiene.py` — private IPs, personal paths,
    `From:` headers, internal-ID tokens, and receipt link integrity.
- [x] `scripts/reproduce_paper.sh` — all receipt pins ok, engine ratios ok
    (including `ENGSTRATA3090ROWS`), Lean source pins, paper tables and PDF
    clean (0 overfull boxes).
- [x] Warm end-to-end RTX 3090 Strata Q4Lite + DFlash2 managed decode receipt
    (`receipts/2026-12-19-rtx3090-strata-e2e-managed/README.md`, pinned as
    `ENGSTRATA3090` / `ENGSTRATA3090ROWS`): zero opt-in env vars
    (`splice up Qwen4-35B-A3B-Compact.strata`), warm RAM-locked PLE-Q8
    (20.27 GiB, 0 expert drive reads), zero serial fallback on widths 7–8,
    **pooled decode milestone `>= 300 tok/s` met** at `303.79 tok/s` decode
    (`302.21` pure post-prefill) vs `138.27` plain (`2.197x`; peak prompt
    `446.97 tok/s`), `48/48` ABBA legs bit-identical and `12/12` cross-binary
    FNV-64 exact, `splice doctor` rc=0, live unbuffered streaming `[DONE]`
    (`68.5 ms` upper median TTFT), `/v1/splice/stats`, and live positive-temperature
    `SEND_LOGITS` fallback verified. **Pooled 12-prompt HTTP client-wall
    (incl. prefill) remains below 300 tok/s** (`280.35 tok/s` buffered vs
    `133.22` plain, `2.104x`; `272.08 tok/s` live unbuffered streaming wall;
    single chat sample `387.94 tok/s` wall) and is tracked separately from the
    decode milestone.

## Verified clean

- No tracked-file lane tokens, lab hostnames, broker ticket IDs, private
  IPs, or personal paths remain (scan over all `git ls-files` text
  content, enforced by `tools/test_launch_hygiene.py`).
- Full git history was previously scanned for secrets: zero keys, tokens,
  or credentials found.
- Repo is currently **private**; history contains the scrubbed strings in
  earlier commits — acceptable while private, and the public flip should
  either squash-merge the scrub onto a fresh `main` or accept that old
  commits remain reachable. Decide at flip time.

## Remaining before public v1.0.0

- CI green on the release PR (all suites).
- Cross-family review GREEN at exact head.
- Merge the release PR.
- Tag `v1.0.0` on the merge commit.
- Flip repository visibility to public (explicit release-owner action).
- Post-release: publish `pip install` artifacts if/when packaging is
  decided — package versions are already `1.0.0`.
