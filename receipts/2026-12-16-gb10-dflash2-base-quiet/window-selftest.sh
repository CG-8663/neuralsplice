#!/usr/bin/env bash
# window.sh must bring the co-tenant back however a window ends. This runs it against a throwaway container
# and a private lock: a clean exit, a failing command, SIGTERM and SIGKILL. The real SGLang is not touched.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
c=p2v2-window-selftest
export SGLANG=$c LOCK=/tmp/p2v2-window-selftest.lock HEALTH=http://127.0.0.1:8098/health MIN_GB=1 NEED_GB=1
image=$(docker inspect -f '{{.Config.Image}}' sglang-decision)
docker rm -f "$c" > /dev/null 2>&1
docker run -d --name "$c" --entrypoint sleep "$image" 3600 > /dev/null || { echo "SELFTEST_SETUP_FAILED"; exit 2; }
running() { [ "$(docker inspect -f '{{.State.Running}}' "$c")" = true ]; }
fail=0
check() {  # check NAME: the container is up again, the lock is free and nothing of the window survives
    sleep "${2:-1}"
    if running && ! pgrep -f '^sleep 777$' > /dev/null && flock -n "$LOCK" true; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi
}
bash "$here/window.sh" 30 true > /dev/null;            running && [ "$(head -1 "$LOCK")" = free ] || fail=1; check "clean exit"
bash "$here/window.sh" 30 false > /dev/null;           [ $? -eq 1 ] || fail=1; check "failing command"
bash "$here/window.sh" 30 sh -c 'docker inspect -f "{{.State.Running}}" '"$c"' | grep -qx false' > /dev/null || fail=1
check "container is down inside the window"
for sig in TERM KILL; do
    bash "$here/window.sh" 30 sleep 777 > /dev/null 2>&1 &
    w=$!
    # Signal only once the window is open: the container is down and the command itself is running.
    for _ in $(seq 90); do ! running && pgrep -f '^sleep 777$' > /dev/null && break; sleep 1; done
    if running || ! pgrep -f '^sleep 777$' > /dev/null; then echo "FAIL $sig: the window never opened"; fail=1; fi
    kill "-$sig" "$w"; wait "$w" 2> /dev/null
    # SIGKILL skips the trap that stops the command; the watcher only restarts the container. The orphan
    # (this test's own sleep, found by its marker) is reaped here by PID.
    [ "$sig" = TERM ] || for pid in $(pgrep -f '^sleep 777$'); do kill "$pid"; done
    check "SIG$sig" 6
done
docker rm -f "$c" > /dev/null
rm -f "$LOCK"
[ $fail -eq 0 ] && echo WINDOW_SELFTEST_OK || echo WINDOW_SELFTEST_FAILED
exit $fail
