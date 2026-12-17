#!/usr/bin/env bash
set -uo pipefail
R=/home/joshuawarren/scratch/wB1-ns-gb10
E=/home/joshuawarren/strata-q4lite-sm121/strata-q4-lite
export LD_LIBRARY_PATH=/home/joshuawarren/strata-q4lite-sm121
D=/home/joshuawarren/.local/share/strata/Strata-data/models/qwen4-35b-a3b
BASE="--model $D/Qwen4-35B-A3B-Compact.strata --ple-gguf $D/Qwen4-35B-A3B-PLE-Q4.gguf --prompts $R/strata-prompts.txt --gen 192"
for K in 1 2 3; do
  OUT=$R/strata-panel-k$K
  mkdir -p "$OUT"
  # ABBA per K: plain(A) spec(B) spec(B) plain(A)
  for leg in P1 M1 M2 P2; do
    if [ "${leg:0:1}" = "M" ]; then EXTRA="--mtp $D/Qwen4-35B-A3B-MTP.strata --spec $K"; else EXTRA=""; fi
    echo "=== K$K LEG $leg $(date -u +%FT%TZ) ==="
    $E $BASE $EXTRA > "$OUT/$leg.txt" 2>&1
    echo "K$K LEG $leg rc=$?"
  done
done
echo "STRATA_PANEL_DONE"
