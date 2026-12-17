#!/usr/bin/env bash
set -uo pipefail
R=/home/joshuawarren/scratch/wB1-ns-gb10-prism
export R MODEL=$R/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  PANEL=$R/panel-prompts.json \
  DRAFT=/home/joshuawarren/scratch/wAY-q4/dflash2-Q8_0.gguf \
  DRAFT_SPEC=draft-dflash \
  SPEC_K=3 PAIRS=2 N_DECODE=192
cd "$R"
exec python3 "$R/abba.py"
