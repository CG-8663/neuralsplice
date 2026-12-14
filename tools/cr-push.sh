#!/bin/bash
# cr-push.sh — parallel-stream file upload: split -> N ssh streams -> concat -> sha256 verify.
# Usage: cr-push.sh [-n STREAMS] LOCAL_FILE USER@HOST:REMOTE_PATH [SSH_OPTS...]
# Single ssh cat saturates ~16MB/s over WAN (TCP window x RTT); N streams approach link rate.
set -euo pipefail
N=8
[ "${1:-}" = "-n" ] && { N=$2; shift 2; }
SRC=$1; DST=$2; shift 2
HOST=${DST%%:*}; RPATH=${DST#*:}
quote_remote() { printf "'%s'" "$(printf "%s" "$1" | sed "s/'/'\\''/g")"; }
RQ=$(quote_remote "$RPATH")
SIZE=$(stat -c%s "$SRC")
CH=$(( (SIZE + N - 1) / N ))
CH=$(( (CH + 1048575) / 1048576 * 1048576 ))   # 1MB-align
T0=$(date +%s.%N)
RD=$(dirname "$RPATH"); RDQ=$(quote_remote "$RD")
ssh "$@" "$HOST" "mkdir -p $RDQ && rm -f $RQ.part.*"
for i in $(seq 0 $((N-1))); do
  off=$((i*CH)); [ $off -ge $SIZE ] && break
  (dd if="$SRC" bs=1M iflag=skip_bytes,count_bytes skip=$off count=$CH 2>/dev/null | ssh "$@" "$HOST" "cat > $RQ.part.$(printf %02d $i)") &
done
wait
ssh "$@" "$HOST" "cat $RQ.part.* > $RQ && rm -f $RQ.part.*"
L_SHA=$(sha256sum "$SRC" | cut -d' ' -f1)
R_SHA=$(ssh "$@" "$HOST" "sha256sum $RQ | cut -d' ' -f1")
[ "$L_SHA" = "$R_SHA" ] || { echo "SHA MISMATCH $SRC"; exit 1; }
T1=$(date +%s.%N)
echo "$SRC -> $DST: $(echo "$SIZE/1048576/($T1-$T0)" | bc) MB/s (n=$N, $(echo "$SIZE/1048576"|bc)MB, $(echo "$T1-$T0"|bc)s)"
