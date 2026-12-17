# NeuralSplice 1.0.0 release checklist

This PR prepares the v1.0.0 release. It does **not** flip repository
visibility — that is a separate, explicit step after this lands and CI is
green.

## Done in this PR

- [x] Version bump `0.1.0` → `1.0.0` in all five Python packages
      (`composer`, `layer-splice`, `spec-fabric`, `xkv-bridge`, `oecp`),
      `hccomposer.__version__`, and the bare-worker Cargo manifests.
- [x] Privacy scrub of tracked files for public release:
  - Lane IDs (`w71`–`w9z` family tokens) replaced with `agent` across
    ~270 text files; zero remaining hits verified by token scan.
  - Lane-prefixed receipt directories and files renamed to `agent-*`
    (108 git renames under `layer-splice/receipts/`,
    `xkv-bridge/receipts/`, `receipts/`).
  - Lab hostnames and aliases removed: `jw16*`, `jarvis-ml`, `mbp16`,
    `16m1mbp`, `macstudio`, `jw14m2` → neutral labels
    (`m1max-host`, `m1max-host-linux`, `rtx3090-host`,
    `mac-desktop`, `m2-host`).
  - `joshuawarren` Unix username → `agent` in receipt logs
    (`joshuawarren.com` author URL intentionally kept).
  - `/tmp/`, home-directory scratch paths and `/home/<user>` /
    `/Users/<user>` paths stripped or neutralized in receipts.
- [x] `paper/verified_receipts.json` pins updated: renamed paths and
    recomputed SHA-256 for the 13 pinned files whose bytes changed.
- [x] `paper/ablations.json` regenerated (`pins_sha256` refreshed).
- [x] `tools/test_launch_hygiene.py` — 5/5 pass (private IPs, personal
    paths, `From:` headers, receipt link integrity).
- [x] `scripts/reproduce_paper.sh --no-pdf` — all 59 receipt pins ok,
    engine ratios ok, Lean source pins 5/5, paper stage ok.

## Verified clean

- No tracked-file lane tokens, lab hostnames, private IPs, or personal
  paths remain (scan over all `git ls-files` text content).
- Full git history was previously scanned for secrets: zero keys, tokens,
  or credentials found.
- Repo is currently **private**; history contains the scrubbed strings in
  earlier commits — acceptable while private, and the public flip should
  either squash-merge this scrub onto a fresh `main` or accept that old
  commits remain reachable. Decide at flip time.

## Remaining before public v1.0.0

- [ ] CI green on this PR (all suites).
- [ ] Cross-family review GREEN at exact head.
- [ ] Merge this PR.
- [ ] Tag `v1.0.0` on the merge commit.
- [ ] Flip repository visibility to public (explicit Main/Joshua action).
- [ ] Post-release: publish `pip install` artifacts if/when packaging is
      decided — package versions are already `1.0.0`.
