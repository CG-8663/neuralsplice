#!/usr/bin/env bash
# Set WORK, STRATA_BIN, DRAFT_PACK, PROMPTS12, MODEL_DIR and GPU_LOCK first.
# Is the host-expert PCIe traffic a property of the frozen placement I used, or of the shipped default (runtime usage tracking: --usage-swaps 64 promotes the experts the prompt uses)?
# Legs (F = frozen as in the WIN_GROUP ABBA, U = usage tracking on, 64 swaps per round, profile file off so nothing is read or written): F U U F. 12 prompts x 96 tokens, EXACT tree-16,
# reserve 4000, WIN_GROUP off. Each leg: engine log stamped with `ts`, NVML PCIe samples once a second, 22,400 MiB watchdog, shared lock, quiet-card start gate.
set -uo pipefail
R=$WORK; O=${O:-$R/out/adapt-$(date -u +%Y%m%dT%H%M%SZ)}; mkdir -p "$O"
B=$STRATA_BIN; P=$MODEL_DIR; PACK=$DRAFT_PACK
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
exec 9>$GPU_LOCK; flock -w 28800 9 || { echo "lock wait expired" > "$O/STATUS"; exit 5; }
n=0
for leg in F U U F; do
  n=$((n + 1)); tag=$(printf "L%d-%s" "$n" "$leg")
  u=$(used); [ "$u" -lt 4500 ] || { echo "$tag SKIPPED card=$u" >> "$O/STATUS"; continue; }
  sw=(--usage-swaps 0 --usage-profile off); [ "$leg" = U ] && sw=(--usage-swaps 64 --usage-profile off)
  nvidia-smi dmon -s t -d 1 -o T > "$O/dmon-$tag.txt" 2>&1 & DM=$!
  STRATA_BW_Q4=1 STRATA_BW_Q4_EXACT=1 ionice -c2 -n7 nice -n 10 stdbuf -oL -eL "$B" --model "$P/Qwen4-35B-A3B-Balanced.strata" --ple-gguf "$P/Qwen4-35B-A3B-PLE-Q4.gguf" --gpu 0 --ple-io ram \
    --vram-reserve-mib 4000 "${sw[@]}" --draft-model "$PACK" --tree 16 --draft-conf 0.35 --prompts "$PROMPTS12" --gen 96 2>&1 | ts '%T' > "$O/$tag.log" &
  EP=$!; peak=0
  while kill -0 "$EP" 2>/dev/null; do c=$(used); [ "${c:-0}" -gt "$peak" ] && peak=$c; [ "${c:-0}" -gt 22400 ] && { pkill -x strata-q4-lite; echo "KILL $tag $c" >> "$O/STATUS"; }; sleep 1; done
  kill "$DM" 2>/dev/null
  echo "$tag peak=${peak}MiB $(rg -a -o 'SUMMARY:.*' "$O/$tag.log" | cut -c1-170) | $(rg -a -o 'usage tracking:.*' "$O/$tag.log" | cut -c1-200)" >> "$O/STATUS"
done
echo "end $(date +%T)" >> "$O/STATUS"; cat "$O/STATUS"; echo "OUT=$O"
