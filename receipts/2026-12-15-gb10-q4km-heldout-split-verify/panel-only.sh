#!/usr/bin/env bash
# Rerun the panel step of run.sh alone (exactness and costs already passed), same preconditions.
set -u
R=$HOME/scratch/agent-q4ho
export CUDA_VISIBLE_DEVICES=0
avail_gb() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
[ "$(avail_gb)" -ge 36 ] || { echo "RUN_REFUSED MemAvailable=$(avail_gb)GB < 36"; exit 3; }
sha256sum -c "$R/logs/runtime.sha256" > /dev/null || { echo RUNTIME_CHANGED; exit 1; }
python3 "$R/abba.py"
echo "HO_DONE rc=$?"
