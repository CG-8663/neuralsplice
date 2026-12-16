#!/usr/bin/env bash
# The registered panel on the Qwen3-32B target with the worker that keeps VERIFY inside one KV pad block:
# its startup calibration, both draft candidates, the draft pick, calibration, training, two ABBA halves.
set -uo pipefail
R=$HOME/scratch/fable-ns-proof3
cd "$R" || exit 1
# 30 GB could not be met with the resident servers loaded; the job runs as the first OOM victim (queue32.sh).
export OUT=$R/out32 MIN_GB=24
mkdir -p "$OUT"
cp "$R"/out/ids-*.json "$OUT"/
bash run.sh probe || exit 5
grep -E "calibration|verify_limit" /tmp/ls-tgt-specsplit-p3probespecsplit.log
grep -c "^FAIL" /tmp/ls-tgt-specsplit-p3probespecsplit.log
grep -q "verify_limit=4" /tmp/ls-tgt-specsplit-p3probespecsplit.log || { echo "ADMIT_FAILED"; exit 5; }
DRAFT=$HOME/models/gguf/split-harness/Qwen3-1.7B-Q4_K_M.gguf DRAFT_LAYERS=28 TAG=17 bash run.sh probe || exit 5
pick=$(python3 -c "
import json, sys
tok = [json.load(open(p))['arms']['specsplit']['decode_tok_s'] for p in sys.argv[1:]]
print('4b' if tok[0] >= tok[1] else '17', tok)" "$OUT/probe-specsplit.json" "$OUT/probe17-specsplit.json")
echo "DRAFT_PICK $pick"
case "$pick" in 17*) export DRAFT=$HOME/models/gguf/split-harness/Qwen3-1.7B-Q4_K_M.gguf DRAFT_LAYERS=28 ;; esac
bash run.sh calib && bash run.sh train && ABBA_DIR=abba-a bash run.sh abba && ABBA_DIR=abba-b bash run.sh abba
python3 summarize.py "$OUT"
