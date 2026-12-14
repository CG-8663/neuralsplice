#!/bin/sh
# splice-healthcheck.sh [BASE_URL] — exit 0 when the front door answers
# /v1/splice/ready with 200 within three tries, 1 otherwise. Runs
# standalone or under splice-frontdoor-healthcheck.service (whose
# ExecStartPost performs the restart on failure).
set -u
url=${1:-http://127.0.0.1:18092}
i=0
while [ "$i" -lt 3 ]; do
    code=$(curl -fsS -o /dev/null -w '%{http_code}' --max-time 3 \
        "$url/v1/splice/ready" 2>/dev/null || echo 000)
    [ "$code" = "200" ] && exit 0
    i=$((i + 1))
    [ "$i" -lt 3 ] && sleep 2
done
exit 1
