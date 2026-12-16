#!/usr/bin/env bash
# Start the co-tenant SGLang container when it fits, and never leave it crash-looping. window.sh calls this to
# end every window. Why not a plain `docker start`: on 2026-12-16 at 10:20Z a plain start reloaded the container
# while 15 GB of file pages were stuck under writeback; the host went out of memory and docker restarted the
# container into the same wall four times before it was stopped by hand (README.md, "The host incident").
#   sglang-start.sh [MAX_SECONDS]      NEED_GB: reclaimable memory required before a start (default 78)
# Starts the container only when MemAvailable minus the pages under writeback covers NEED_GB. If docker then has
# to restart it (an out-of-memory kill), it is stopped at once, NEED_GB goes up by 5 and the start is retried.
set -u
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q GB10 || { echo "not a GB10 host"; exit 1; }
c=${SGLANG:-sglang-decision}
health=${HEALTH:-http://127.0.0.1:30000/health}
need=${NEED_GB:-78}
deadline=$(( $(date +%s) + ${1:-10800} ))
say() { echo "$(date -u +%FT%TZ) $*"; }
real_avail() { awk '/MemAvailable/ {a=$2} /^Writeback:/ {w=$2} END {printf "%d", (a - w) / 1048576}' /proc/meminfo; }
waited=0
while [ "$(date +%s)" -lt "$deadline" ]; do
    if [ "$(docker inspect -f '{{.State.Running}}' "$c")" = true ]; then
        if curl -fsS -m 3 -o /dev/null "$health" 2> /dev/null; then
            say "SGLANG_HEALTHY restarts=$(docker inspect -f '{{.RestartCount}}' "$c") real_avail=$(real_avail)GB"
            exit 0
        fi
        if [ "$(docker inspect -f '{{.RestartCount}}' "$c")" != 0 ]; then
            docker stop -t 10 "$c" > /dev/null
            need=$((need + 5))
            say "SGLANG_KILLED_WHILE_LOADING stopped again; next start needs ${need}GB"
            sleep 60
        fi
        sleep 5
        continue
    fi
    a=$(real_avail)
    if [ "$a" -ge "$need" ]; then
        docker start "$c" > /dev/null
        say "SGLANG_START real_avail=${a}GB need=${need}GB"
        sleep 5
    else
        [ $((waited % 20)) -eq 0 ] && say "WAIT real_avail=${a}GB < ${need}GB writeback=$(awk '/^Writeback:/ {printf "%.1f", $2/1048576}' /proc/meminfo)GB"
        waited=$((waited + 1))
        sleep 15
    fi
done
say "SGLANG_GUARD_GAVE_UP container running=$(docker inspect -f '{{.State.Running}}' "$c")"
exit 1
