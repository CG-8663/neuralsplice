#!/usr/bin/env bash
# GB10-lane variant of the shared gpu-window script: same flock + busy + MemAvailable gate, but NO
# sglang-decision lifecycle (container already Exited; restarting it would change
# host state). karpo-venv resident added to busy() exclusions (fleet service).
set -uo pipefail
LANE=gb10-aldrise
LOCK=${LOCK:-/tmp/spark-gpu.lock}
MIN_GB=${MIN_GB:-45}
max=${1:?seconds}; shift
[ "$(hostname)" = gb10-host ] || { echo "wrong host"; exit 1; }
now() { date -u +%FT%TZ; }
avail_gb() { awk "/MemAvailable/ {printf \"%d\", \$2/1048576}" /proc/meminfo; }
busy() {
    nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -E "sglang|karpo-venv|$HOME/llama.cpp/build/bin/llama-server" && return 0
    pgrep -af "[a]bba.py" && return 0
    head -1 /tmp/yukon-gpu.owner 2> /dev/null | grep -x modelset-v3
}
exec 9>> "$LOCK"
flock -w "$max" 9 || { echo "LOCK_HELD after ${max}s by: $(head -1 "$LOCK")"; exit 4; }
t0=$(date +%s)
while :; do
    if ! busy > /dev/null; then
        sleep 20
        busy > /dev/null || break
    fi
    [ $(( $(date +%s) - t0 )) -lt "$max" ] || { echo "STILL_BUSY after ${max}s: $(busy | head -2)"; exit 4; }
    sleep 15
done
printf "%s\n%s pid %s\n" "$LANE" "$(now)" "$$" > "$LOCK"
child=
restore() {
    trap - EXIT ERR
    [ -z "$child" ] || kill -TERM -- "-$child" 2> /dev/null
    printf "free\nreleased by %s %s\n" "$LANE" "$(now)" > "$LOCK"
}
trap restore EXIT
trap "exit 1" ERR
trap "exit 130" INT TERM HUP
setsid "$@" < /dev/null &
child=$!
echo "WINDOW_START $(now) MemAvailable=$(avail_gb)GB"
echo "CARD $(nvidia-smi --query-compute-apps=name,used_memory --format=csv,noheader | tr "\n" ";")"
wait "$child"
rc=$?
echo "WINDOW_END rc=$rc $(now)"
exit $rc
