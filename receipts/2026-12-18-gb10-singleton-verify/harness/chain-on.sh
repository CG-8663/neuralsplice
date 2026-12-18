#!/usr/bin/env bash
# Wait for control panel WINDOW_END; launch singleton-ON arm only on rc=0.
cd /home/joshuawarren/scratch/wAY-gb10-aldrise
while ! grep -q "WINDOW_END rc=" panel-off.log 2>/dev/null; do sleep 30; done
rc=$(grep -o "WINDOW_END rc=[0-9]*" panel-off.log | tail -1 | cut -d= -f2)
echo "chain: control rc=$rc $(date -u +%FT%TZ)"
if [ "$rc" = "0" ]; then
  B_ENV=LS_CUDA_SINGLETON_VERIFY=1 MIN_GB=26 nohup bash window-wai.sh 14000 bash inner-aldrise.sh > panel-on.log 2>&1 &
  echo "chain: treatment launched pid $!"
else
  echo "chain: control failed rc=$rc — treatment NOT launched"
fi
