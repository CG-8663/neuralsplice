# RTX 3090 (sm_86): Qwen4-35B-A3B split VERIFY admitted on Ampere, DFlash2 managed decode lossless, 1.06x plain on held-out prompts

Date: 2026-12-16. Host: rtx3090-host, one NVIDIA GeForce RTX 3090 24 GB (cc 8.6), driver 595.112.07, CUDA 12.0 toolkit.
The production `qmd` process (about 3 GiB) shared the card in `exact`, `run-k4`, `run-k3` and `run-k2`. `heldout-k2`
started on an empty card while `qmd` was reloading after the service restart described below; its baseline rose from
12 to about 2.5 GiB during the run (`heldout-k2/gpu.csv`, `pre.txt` lists no compute app). This lane stopped nothing.
Every run required ≥ 18 GiB free at start. The card peaked at 19544 MiB in total (`*/gpu.csv`, one sample a second).

## Result

Before this branch, `ggml_cuda_splice_q4_v1` answered only Blackwell. On an RTX 3090 the worker therefore never
admitted Qwen4 split VERIFY: a managed round verified one row at a time and could not beat plain decode. With the
floor lowered to Ampere (the worker's load-time calibration still gates admission), the 3090 passes every exactness
probe, and managed decode with the public DFlash2 drafter is lossless on every leg:

| Panel (`receipt.json` per directory) | K | Pairs | Legs token-identical | Stock | Plain worker | Managed | × plain | × stock |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Held-out, 8 prompts** (`heldout-k2`) | 2 | 4 | **88/88** | 111.57 | 116.56 | **123.52** | **1.060** | **1.107** |
| #106 panel, 12 prompts (`run-k2`) | 2 | 2 | 84/84 | 111.33 | 116.63 | 120.53 | 1.034 | 1.083 |
| #106 panel (`run-k3`) | 3 | 2 | 84/84 | 112.23 | 115.55 | 114.99 | 0.995 | 1.025 |
| #106 panel, door default `--spec-k 4` (`run-k4`) | 3* | 4 | 132/132 | 114.35 | 116.59 | 111.80 | 0.959 | 0.978 |

tok/s pooled over all timed legs; × plain is the A legs' seconds over the B legs' seconds (`abba.py`).
\* `--spec-k 4` and `--spec-k 3` made identical offers (2.94 proposals per round, the same accepted counts per pair):
the worker's default `--draft-n-max` caps the drafter at 3, so the door default ran K = 3.

K = 2 was chosen on the #106 panel after K = 3 and K = 4 lost there. The held-out set
(`../2026-12-14-rtx5060ti-qwen4-split-verify/heldout-prompts.json`, sha256 `8362f07f...`) was not used for that choice,
so `heldout-k2` is the result to quote. Its pairs: 0.984, 1.083, 1.099, 1.079. The first managed leg (B1) was the
slowest managed leg in all four runs. Its source is not attributed.

| Held-out domain | × plain | Accepted per round |
|---|---:|---:|
| editing | 1.151 | 1.35 |
| reasoning | 1.122 | 1.29 |
| coding | 1.012 | 1.10 |
| summarization | 0.976 | 1.03 |

## Exactness (`exact/`, `LS_Q4_SPLIT_VERIFY=1`)

| Probe | Result |
|---|---|
| `test_cuda_verify` (widths 2-4, prefixes 48/90/128/255, all 248320 logits per row vs serial) | **36/36** rows bit-identical |
| `--ngram8` (every width to 9) | **176/176** |
| `--resident` (`n_rs_seq` = 3) | **176/176** rows, **16/16** ring rollbacks bit-identical |
| `test_managed_live.py`, K = 7 with `--draft-chain` (`run-k4/managed-live.log`) | PASS: 3 prompts × 128 raw IDs identical to the drafter-free serial worker (managed, K = 0, plain, rollback, `drive`, door) |
| Every managed leg (`*/worker-lines.log`) | `Qwen4 split VERIFY calibration rows=0 rollbacks=0 (0 = exact) -> on`, `verify_limit=4`; every plain leg `verify_limit=1` |

## Why the margin is small on this card

W-row decode cost, 255-token prefix (`exact/cost-split*.log`):

| W | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| split on (exact), ms | 8.22 | 11.13 | 13.55 | 16.36 |
| split off (stock kernels, not exact), ms | 8.09 | 9.38 | 10.85 | 12.02 |

A K = 3 round costs 2.6 ms of drafting plus 18.0 ms of VERIFY and commits 2.39 tokens: 8.6 ms per token, the same as
plain decode (8.6 ms). K = 2 verifies 3 rows (15.0 ms) and commits 2.18 tokens: 8.0 ms per token. Most of the
remaining cost is exactness: at W = 4 the exact kernels take 36% longer than the stock batched kernels. Cheaper
row-invariant kernels, or a drafter that costs less than 2.5 ms per round, is where more speed is.

## Setup

- Target: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (two shards; shard 1 sha256 `6c9edd5e...`, the canonical file of the earlier
  M2 Max run). CUDA0 model buffer 13373 MiB, 42/42 layers offloaded; the n-gram shard stays lazy on the host.
- Drafter: `dflash2-Q8_0.gguf`, sha256 `1e439e77...704a` (#94, #106).
- Code: this branch at `a121584` (`tree_dirty: false` in every `meta.json`); llama.cpp `fb8774a7` + this branch's
  `llama-cuda-verify.patch`, sm_86 (`runtime.sha256`). Stock arm: a clean `fb8774a7` `llama-server` built on this host
  by lane agent (the #93 stock binary), sha256 `a337e346...`.
- Harness: `../2026-12-16-gb10-dflash2-base-quiet/panel.py` over `../2026-12-15-gb10-dflash2-managed-decode/abba.py`,
  unchanged except the `EXPECT_DEVICE='RTX 3090'` and `STOCK_MIB_MIN=12000` knobs this branch adds. Order S0 S1, ABBA
  pairs, S2; a fresh worker per prompt. `jv-build.sh`, `jv-exact.sh`, `jv-panel.sh` are the exact host scripts.
- The exactness and cost logs were taken before the branch was rebased onto `6ae2a10`. The patch file (`d1926a4c...`)
  and the worker binary (`1193b1b6...`) are identical before and after; `splice-core` was rebuilt after the rebase,
  before any panel.

## Production event during `run-k2`

`remnic.service` (whose in-process `qmd` holds the card) exited with status 1 at 15:58:46Z, during `run-k2`.
systemd restarted it at 16:00:23Z. Its `qmd` process started at 16:01:25Z but held no GPU memory when `heldout-k2`
began at 16:01:27Z; it loaded during that run. The daemon logged no fatal line; the daily `qmd embed` batch had
finished with exit code 0 at 15:58:42. In the 30 s before the exit the card held at most 19476 MiB of 24576 MiB
(`run-k2/gpu.csv`). Earlier restarts in that unit's journal are SIGKILLs. The cause is not determined, and this run
is not excluded. It was reported to the host owner.

## Not checked

- Sampling: every leg is greedy.
- A quiet card for the K-selection panels: `qmd` (about 3 GiB) was resident and idle at their start. The held-out run
  had a different co-tenant state (see above). Each ratio is measured within one run.
- The base `UD-Q4_K_M` target of #106: its GPU-side weights (22 GiB) do not fit beside the resident production process.
- #107's Strata worker on this card: Strata is not built here and there is no qwen4exp pack.
