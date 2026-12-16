#!/usr/bin/env bash
# Wait until no other benchmark holds the card, take the pool lock for this lane, run one stage, give the lock back.
# usage: [MIN_GB=N] when-free.sh MAX_WAIT_SECONDS command [args...]   (MIN_GB: also wait for that much free memory)
set -uo pipefail
R=$HOME/scratch/fable-ns-proof3
LOCK=/tmp/yukon-gpu.owner
max=${1:?seconds}; shift
# Residents that are always loaded: sglang and the two ~/llama.cpp servers. Anything else on the card, or another
# lane's panel driver between legs, is a benchmark that this lane must not overlap.
busy() {
    nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -E "sglang|$HOME/llama.cpp/build/bin/llama-server|fable-ns-proof3" && return 0
    pgrep -af '[a]bba.py' | grep -v fable-ns-proof3
}
t0=$(date +%s)
while :; do
    if ! busy > /dev/null && [ "$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo)" -ge "${MIN_GB:-0}" ]; then
        sleep 20
        busy > /dev/null || break
    fi
    [ $(( $(date +%s) - t0 )) -lt "$max" ] || { echo "STILL_BUSY after ${max}s: $(busy | head -2)"; exit 4; }
    sleep 15
done
# Only a lock we did not write is "as found"; a stale copy of ours must not be restored over someone else's.
head -1 "$LOCK" | grep -qx fable-ns-proof3 || cp "$LOCK" "$R/out/lock-as-found.txt"
printf 'fable-ns-proof3\n%s\n' "$(date -u +%FT%TZ)" > "$LOCK"
echo "WINDOW_START $(date -u +%FT%TZ) waited=$(( $(date +%s) - t0 ))s"
"$@"; rc=$?
cp "$R/out/lock-as-found.txt" "$LOCK"
echo "WINDOW_END $(date -u +%FT%TZ) rc=$rc lock=$(head -1 "$LOCK")"
exit $rc
