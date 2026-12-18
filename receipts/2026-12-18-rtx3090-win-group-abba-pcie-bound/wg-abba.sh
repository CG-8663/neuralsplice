#!/usr/bin/env bash
# Set WORK, STRATA_BIN, DRAFT_PACK, PROMPTS12, MODEL_DIR and GPU_LOCK before running (the private paths of the original run were removed).
# Warmed, process-interleaved ABBA of STRATA_BW_Q4_WIN_GROUP (A = off = shipped default, B = 1) on the RTX 3090, EXACT tree-16, Qwen4-35B-A3B Balanced.
# One process per leg. Each process prints plain decode and tree-16 decode for the same 12 prompts (tokens compared in-process: IDENTICAL / DIFFERENT).
# Order: S0 (A, discarded, warms page cache + PLE table + clocks), then B A A B at each reserve (4000, then 3500). Placement frozen (--usage-swaps 0 --usage-profile off)
# so every leg has the same experts on the card for a given reserve; '% on card' and 'card free before' are logged per leg.
# Safety: waits for $GPU_LOCK; start gate card < 4,500 MiB (only the resident neighbour); watchdog kills this leg's engine above 22,400 MiB total.
set -uo pipefail
R=$WORK; O=${O:-$R/out/wg-abba-$(date -u +%Y%m%dT%H%M%SZ)}; mkdir -p "$O"
B=$STRATA_BIN
P=$MODEL_DIR
PACK=$DRAFT_PACK
PROMPTS=$PROMPTS12
GEN=${GEN:-96}; CEIL=${CEIL:-22400}
LEGS=${LEGS:-"S0:4000:A B:4000:B A:4000:A A:4000:A B:4000:B B:3500:B A:3500:A A:3500:A B:3500:B"}
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
exec 9>$GPU_LOCK; flock -w 28800 9 || { echo "lock wait expired" > "$O/STATUS"; exit 5; }
ionice -c3 nice -n 10 cat "$P/Qwen4-35B-A3B-Balanced.strata" "$P/Qwen4-35B-A3B-PLE-Q4.gguf" "$PACK" > /dev/null
echo "lock held $(date +%T) ulimit-l=$(ulimit -l)" > "$O/STATUS"
n=0
for spec in $LEGS; do
  n=$((n + 1)); IFS=: read -r name res arm <<< "$spec"; tag=$(printf "L%02d-%s-r%s-%s" "$n" "$name" "$res" "$arm")
  u=$(used); if [ "$u" -ge 4500 ]; then echo "$tag SKIPPED: card holds $u MiB" >> "$O/STATUS"; continue; fi
  envs="STRATA_BW_Q4=1 STRATA_BW_Q4_EXACT=1"; [ "$arm" = B ] && envs="$envs STRATA_BW_Q4_WIN_GROUP=1"
  echo "$tag start $(date +%T) card=$u" >> "$O/STATUS"
  # shellcheck disable=SC2086
  env $envs ionice -c2 -n7 nice -n 10 "$B" --model "$P/Qwen4-35B-A3B-Balanced.strata" --ple-gguf "$P/Qwen4-35B-A3B-PLE-Q4.gguf" --gpu 0 --ple-io ram \
    --vram-reserve-mib "$res" --usage-swaps 0 --usage-profile off --draft-model "$PACK" --tree 16 --draft-conf 0.35 --prompts "$PROMPTS" --gen "$GEN" > "$O/$tag.log" 2>&1 &
  ep=$!; peak=0
  while kill -0 "$ep" 2>/dev/null; do
    c=$(used); [ "${c:-0}" -gt "$peak" ] && peak=$c
    if [ "${c:-0}" -gt "$CEIL" ]; then echo "KILL $tag $c" >> "$O/STATUS"; kill "$ep"; break; fi
    sleep 1
  done
  wait "$ep" 2>/dev/null; rc=$?
  echo "$tag rc=$rc peak=${peak}MiB $(rg -a -o 'SUMMARY:.*' "$O/$tag.log" | head -n 1 | cut -c1-170) | $(rg -a -o '[0-9.]+ % of the experts' "$O/$tag.log" | head -n 1)" >> "$O/STATUS"
  grep -q KILL "$O/STATUS" && { echo "stopped after a kill" >> "$O/STATUS"; break; }
done
echo "end $(date +%T)" >> "$O/STATUS"; echo "OUT=$O"
