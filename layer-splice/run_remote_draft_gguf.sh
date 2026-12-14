#!/bin/bash
# Two-host specsplit: local 27B GGUF target + remote 0.8B GGUF draft.
# Reserve ports 7701 and 7702 before launching; never kill unrelated workers.
# usage: run_remote_draft_gguf.sh <SID> <ids-file> <prompt-tokens>
set -u
SID=$1; IDS=$2; PTOK=$3; DSID=${SID}d
LSDIR=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python3}
MDIR=/dev/shm/layersplice-$DSID
MACPY=${DRAFT_PYTHON:-python3}
MACLS=${DRAFT_DIR:?remote layer-splice directory}
MACMODEL=${DRAFT_MODEL:?remote GGUF path}
: "${DRAFT_HOST:?SSH destination}" "${TARGET_ADDR:?target IP}" "${DRAFT_ADDR:?draft IP}" "${TARGET_MODEL:?local GGUF path}"
[[ $SID =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
for value in "$MACPY" "$MACLS" "$MACMODEL" "$TARGET_ADDR" "$DRAFT_ADDR"; do
    [[ $value =~ ^[a-zA-Z0-9_./:-]+$ ]] || exit 2
done
rm -f "/tmp/ls-rd-$SID"

# 1. Precreate w2d file, start d2w in-bridge (creates d2w.shm).
ssh -- "$DRAFT_HOST" "
rm -f /tmp/ls-rd-$SID
umask 077
mkdir -p /tmp/layersplice-$DSID
cd $MACLS
$MACPY -c \"
import sys; sys.path.insert(0, '.')
from layersplice import mailbox as mb
import os
for ch in ('d2w','w2d'):
    p = mb.channel_path('$DSID', ch)
    if not os.path.exists(p):
        mb.ChannelWriter.create('$DSID', ch, (1, 8192), 'u32').close()
print('channels ready')
\"
nohup $MACPY layersplice/ls_bridge.py in --session $DSID --chan d2w --bind $DRAFT_ADDR --allow $TARGET_ADDR --listen 7701 --shape 1,8192 > /tmp/br-d2w-in-$DSID.log 2>&1 &
echo mac-in-pid \$!
"

# 2. target: start w2d in-bridge (binds 7702, attaches when bench creates file)
PYTHONPATH=$LSDIR nohup "$PY" "$LSDIR/layersplice/ls_bridge.py" in --bind "$TARGET_ADDR" --allow "$DRAFT_ADDR" --session "$DSID" --chan w2d --listen 7702 > /tmp/br-w2din-$SID.log 2>&1 &
echo "target w2d-in pid $!"
sleep 1

# 3. launch bench (creates channels, spawns 27B target, waits ready)
cd "$LSDIR"
PYTHONPATH=. LS_DRAFT_REMOTE=1 nohup "$PY" layersplice/ls_bench.py \
  --model "$TARGET_MODEL" \
  --gguf-layers 65 --gguf-vocab 248320 \
  --target-bin "${TARGET_BIN:-$LSDIR/native/ls-worker-llamacpp}" \
  --target-gpu-layers 99 \
  --arms g13c,specsplit --draft-model $MACMODEL --n-draft 4 --draft-op \
  --prompt-ids-file "$IDS" --prompt-tokens $PTOK --n-tokens 128 \
  --session $SID --out receipts/$SID.json > /tmp/bench-$SID.log 2>&1 &
BPID=$!
echo "bench pid $BPID"

# 4. wait for bench to create the draft channels, then wire the cross links
for i in $(seq 1 300); do [ -f $MDIR/d2w.shm ] && [ -f $MDIR/w2d.shm ] && break; sleep 1; done
ls -la $MDIR/
PYTHONPATH=$LSDIR nohup "$PY" "$LSDIR/layersplice/ls_bridge.py" out --session "$DSID" --chan d2w --to "$DRAFT_ADDR:7701" > /tmp/br-d2wout-$SID.log 2>&1 &
echo "target d2w-out pid $!"
ssh -- "$DRAFT_HOST" "cd $MACLS && nohup $MACPY layersplice/ls_bridge.py out --session $DSID --chan w2d --to $TARGET_ADDR:7702 > /tmp/br-w2d-out-$DSID.log 2>&1 & echo mac-out-pid \$!"

# 5. remote GGUF draft worker (llama.cpp/Metal, full model, native seq-state
#    rollback via HAVE_LLAMA_STATE_SEQ)
ssh -- "$DRAFT_HOST" "cd $MACLS/native && nohup ./ls-worker-llamacpp --model $MACMODEL --session $DSID --layers 0:24 --first --last --chan-in d2w --chan-out w2d --ready-file /tmp/ls-rd-$SID --report /tmp/ls-d-$SID.json --threads 10 > /tmp/worker-$SID.log 2>&1 & echo worker-pid \$!"

# 6. ready-file handoff: remote ready -> local rd
( while ! ssh -- "$DRAFT_HOST" "test -f /tmp/ls-rd-$SID" 2>/dev/null; do sleep 1; done; touch /tmp/ls-rd-$SID; echo "remote ready -> touched /tmp/ls-rd-$SID" ) &
echo "orchestration up; bench=$BPID"
wait $BPID
echo "bench done"; python3 -m json.tool receipts/$SID.json | head -60
