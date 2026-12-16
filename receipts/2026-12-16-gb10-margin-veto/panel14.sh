#!/usr/bin/env bash
# The margin-veto panel on the Qwen3-14B target, run while the 32B target cannot load (a 25 GB tenant arrived on
# the host). Same stages, prompts, gates and draft rule as panel.sh.
set -uo pipefail
R=$HOME/scratch/fable-ns-proof3
cd "$R" || exit 1
export TARGET=$HOME/models/spark-bench/qwen3-14b.Q4_K_M.gguf TARGET_LAYERS=40 MIN_GB=16 OUT=$R/out14
mkdir -p "$OUT"
cp "$R"/out/ids-*.json "$OUT"/
bash run.sh probe || exit 5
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
