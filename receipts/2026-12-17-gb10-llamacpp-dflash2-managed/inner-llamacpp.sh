#!/usr/bin/env bash
set -uo pipefail
R=$HOME/scratch/ns-gb10-panel
export R MODEL=$R/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  PANEL=$R/panel-prompts.json DRAFT=$HOME/scratch/agent-q4/dflash2-Q8_0.gguf \
  SPEC_K=3 PAIRS=4 N_DECODE=192
cd "$R"
exec python3 "$R/abba.py"
