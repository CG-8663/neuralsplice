#!/usr/bin/env bash
# One exclusive, quiet GPU window on the DGX Spark.
#   [MIN_GB=N] window.sh MAX_WAIT_SECONDS command [args...]
# Holds flock(1) on /tmp/spark-gpu.lock (first line: the holder, "free" once released) so this lane and
# Proof 3 never overlap, stops the co-tenant SGLang container for the length of the command, and brings it
# back however the command ends: an EXIT trap (ERR, INT, TERM and HUP exit through it), and a detached
# watcher that outlives a SIGKILL of this script. Both go through sglang-start.sh, which starts the container
# as soon as the host has the memory for it and never leaves it crash-looping.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
LANE=fable-ns-proof2-v2
# The three below are overridden only by window-selftest.sh, which exercises the traps on a throwaway container.
LOCK=${LOCK:-/tmp/spark-gpu.lock}
SGLANG=${SGLANG:-sglang-decision}
HEALTH=${HEALTH:-http://127.0.0.1:30000/health}
MIN_GB=${MIN_GB:-45}
max=${1:?seconds}; shift
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q GB10 || { echo "not a GB10 host"; exit 1; }
now() { date -u +%FT%TZ; }
avail_gb() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
# Residents that stay loaded: SGLang and the ~/llama.cpp servers. Anything else on the card, a panel driver
# between two legs, or Proof 3's own window marker is a benchmark this window must not overlap.
busy() {
    nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -E "sglang|$HOME/llama.cpp/build/bin/llama-server" && return 0
    pgrep -af '[a]bba.py' && return 0
    head -1 /tmp/yukon-gpu.owner 2> /dev/null | grep -x fable-ns-proof3
}

exec 9>> "$LOCK"
flock -w "$max" 9 || { echo "LOCK_HELD after ${max}s by: $(head -1 "$LOCK")"; exit 4; }
t0=$(date +%s)
while :; do
    if ! busy > /dev/null; then
        sleep 20   # a gap between two legs of someone else's panel is not a free card
        busy > /dev/null || break
    fi
    [ $(( $(date +%s) - t0 )) -lt "$max" ] || { echo "STILL_BUSY after ${max}s: $(busy | head -2)"; exit 4; }
    sleep 15
done
printf '%s\n%s pid %s\n' "$LANE" "$(now)" "$$" > "$LOCK"

child=
restore() {
    trap - EXIT ERR
    # Nothing of this window may still be on the card when the co-tenant comes back.
    [ -z "$child" ] || kill -TERM -- "-$child" 2> /dev/null
    # Hold the lock until the co-tenant answers again: the next window should find the host as this one did.
    SGLANG=$SGLANG HEALTH=$HEALTH bash "$here/sglang-start.sh" "${RESTORE_SECONDS:-14400}"
    printf 'free\nreleased by %s %s\n' "$LANE" "$(now)" > "$LOCK"
}
trap restore EXIT
trap 'exit 1' ERR
trap 'exit 130' INT TERM HUP
# A SIGKILL skips the trap: this watcher brings the container back once the script is gone.
SGLANG=$SGLANG HEALTH=$HEALTH setsid bash -c "while kill -0 $$ 2> /dev/null; do sleep 2; done; exec bash $here/sglang-start.sh 14400" < /dev/null > /dev/null 2>&1 9>&- &

docker stop "$SGLANG" > /dev/null
echo "SGLANG_STOP $(now)"
t1=$(date +%s)
until [ "$(avail_gb)" -ge "$MIN_GB" ]; do
    [ $(( $(date +%s) - t1 )) -lt 120 ] || { echo "WINDOW_REFUSED MemAvailable=$(avail_gb)GB < $MIN_GB"; exit 3; }
    sleep 2
done
echo "WINDOW_START $(now) MemAvailable=$(avail_gb)GB"
echo "CARD $(nvidia-smi --query-compute-apps=name,used_memory --format=csv,noheader | tr '\n' ';')"
echo "UTIL_BEFORE $(for _ in 1 2 3 4 5; do nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader; sleep 1; done | tr '\n' ' ')"
# The command runs in its own process group and the shell waits for it, so a signal reaches the trap at once.
rc=0
setsid "$@" < /dev/null &
child=$!
wait "$child" || rc=$?
child=
echo "UTIL_AFTER $(for _ in 1 2 3 4 5; do nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader; sleep 1; done | tr '\n' ' ')"
echo "WINDOW_END $(now) rc=$rc"
exit "$rc"
