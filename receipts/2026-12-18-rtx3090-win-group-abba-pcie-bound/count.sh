#!/usr/bin/env bash
# Set WORK, STRATA_INSTR_BIN (engine built with route_count_patch.py applied to its q4_engine.cu), DRAFT_PACK, PROMPTS12, MODEL_DIR and GPU_LOCK first.
# Counting run: instrumented private copy of the engine (ROUTE_COUNT_LOG=1 logs, per verify call, how many (token, expert) pairs hit host-resident experts and how many DISTINCT
# host experts they touch). Same command line as the ABBA legs (EXACT tree-16, reserve 4000, frozen placement, 12 prompts x 96 tokens, WIN_GROUP off).
# The logger syncs the stream and copies the routing indices to the host on every verify call, so timings in this run are NOT speed numbers; only the counts are used.
set -uo pipefail
R=$WORK; O=${O:-$R/out/count-$(date -u +%Y%m%dT%H%M%SZ)}; mkdir -p "$O"
B=$R/strata-instr/build/strata-q4-lite; P=$MODEL_DIR; PACK=$DRAFT_PACK
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
exec 9>$GPU_LOCK; flock -w 28800 9 || { echo "lock wait expired" > "$O/STATUS"; exit 5; }
u=$(used); [ "$u" -lt 4500 ] || { echo "GPU busy ($u MiB) after lock" > "$O/STATUS"; exit 3; }
echo "start $(date +%T) card=$u" > "$O/STATUS"
ROUTE_COUNT_LOG=1 STRATA_BW_Q4=1 STRATA_BW_Q4_EXACT=1 ionice -c2 -n7 nice -n 10 "$B" --model "$P/Qwen4-35B-A3B-Balanced.strata" --ple-gguf "$P/Qwen4-35B-A3B-PLE-Q4.gguf" --gpu 0 --ple-io ram \
  --vram-reserve-mib "${RES:-4000}" --usage-swaps 0 --usage-profile off --draft-model "$PACK" --tree 16 --draft-conf 0.35 --prompts "$PROMPTS12" --gen 96 > "$O/count.log" 2>&1 &
ep=$!; peak=0
while kill -0 "$ep" 2>/dev/null; do c=$(used); [ "${c:-0}" -gt "$peak" ] && peak=$c; [ "${c:-0}" -gt 22400 ] && { kill "$ep"; echo KILL >> "$O/STATUS"; }; sleep 1; done
wait "$ep"; echo "rc=$? peak=${peak}MiB end $(date +%T)" >> "$O/STATUS"; rg -a "route-count|SUMMARY" "$O/count.log" | cut -c1-260; echo "OUT=$O"
