#!/usr/bin/env bash
# Set WORK, STRATA_BIN, DRAFT_PACK, PROMPTS12, MODEL_DIR and GPU_LOCK before running (the private paths of the original run were removed).
# PCIe receive rate during decode on the 3090 (Nsight Compute counters are refused: ERR_NVGPUCTRPERM), from NVML via `nvidia-smi dmon -s t` (1 s samples).
# Leg P: plain decode only (no drafter), 1 prompt x 1024 tokens. Leg T: tree-16 EXACT (plain 1024 tokens, then tree 1024). Both reserve 4000, frozen placement, WIN_GROUP off.
# Experts the card does not hold sit in pinned host memory; if kernels read them in place, that shows as sustained rxpci during decode. Load-phase traffic is separated by the log's own timings.
set -uo pipefail
R=$WORK; O=${O:-$R/out/pcie-$(date -u +%Y%m%dT%H%M%SZ)}; mkdir -p "$O"
B=$STRATA_BIN; P=$MODEL_DIR; PACK=$DRAFT_PACK
head -1 "$PROMPTS12" > "$O/p1.txt"
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
exec 9>$GPU_LOCK; flock -w 28800 9 || { echo "lock wait expired" > "$O/STATUS"; exit 5; }
for leg in P T; do
  u=$(used); [ "$u" -lt 4500 ] || { echo "$leg SKIPPED card=$u" >> "$O/STATUS"; continue; }
  extra=(); [ "$leg" = T ] && extra=(--draft-model "$PACK" --tree 16 --draft-conf 0.35)
  nvidia-smi dmon -s t -d 1 -o T > "$O/dmon-$leg.txt" 2>&1 & DM=$!
  STRATA_BW_Q4=1 STRATA_BW_Q4_EXACT=1 ionice -c2 -n7 nice -n 10 stdbuf -oL -eL "$B" --model "$P/Qwen4-35B-A3B-Balanced.strata" --ple-gguf "$P/Qwen4-35B-A3B-PLE-Q4.gguf" \
    --gpu 0 --ple-io ram --vram-reserve-mib 4000 --usage-swaps 0 --usage-profile off "${extra[@]}" --prompts "$O/p1.txt" --gen 1024 2>&1 | ts '%T' > "$O/$leg.log" &
  EP=$!; peak=0
  while kill -0 "$EP" 2>/dev/null; do c=$(used); [ "${c:-0}" -gt "$peak" ] && peak=$c; [ "${c:-0}" -gt 22400 ] && { pkill -x strata-q4-lite; echo "KILL $leg $c" >> "$O/STATUS"; }; sleep 1; done
  kill "$DM" 2>/dev/null
  echo "$leg done peak=${peak}MiB $(date +%T)" >> "$O/STATUS"
done
echo "end $(date +%T)" >> "$O/STATUS"; echo "OUT=$O"
