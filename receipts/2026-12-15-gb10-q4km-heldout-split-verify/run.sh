#!/usr/bin/env bash
# GB10 held-out panel, run half: exactness trio, verify costs, then the 4-pair ABBA panel.
# Preregistered in the notebook before the first run; stops on the first failed gate.
set -u
R=$HOME/scratch/agent-q4ho
native=$R/ns/layer-splice/native
m=$HOME/models/gguf/cos401-qwen4-35b-jwcore-r13-Q4_K_M.gguf
export CUDA_VISIBLE_DEVICES=0
log=$R/logs
avail_gb() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
[ "$(avail_gb)" -ge 36 ] || { echo "RUN_REFUSED MemAvailable=$(avail_gb)GB < 36"; exit 3; }
sha256sum -c "$log/runtime.sha256" > /dev/null || { echo RUNTIME_CHANGED; exit 1; }
sha256sum "$m" | tee "$log/model.sha256"
nvidia-smi --query-gpu=name,compute_cap,utilization.gpu --format=csv,noheader
for mode in "" --ngram8 --resident; do
    LS_Q4_SPLIT_VERIFY=1 timeout 1200 "$native/test_cuda_verify" "$m" $mode > "$log/exact${mode}.log" 2>&1; rc=$?
    echo "EXACT ${mode:-plain} rc=$rc"; grep -E 'bit-identical|^FAIL|GGML_ASSERT' "$log/exact${mode}.log" | head -4
    [ $rc -eq 0 ] || { echo HO_STOPPED; exit 1; }
done
# Costs, worker-matched (n_ctx 4096, 4 outputs/seq, throwaway calibration): mono = plain decode with no
# flag; W=1..4 and the 4,1 cycle under the split VERIFY ring. Two passes, reversed, to expose drift.
for pass in 1 2; do
    if [ $pass = 1 ]; then pats="mono 1 2 3 4 4,1"; else pats="4,1 4 3 2 1 mono"; fi
    for p in $pats; do
        if [ "$p" = mono ]; then
            out=$(WFP_NCTX=4096 WFP_OUTMAX=4 timeout 600 "$R/verify-cost" "$m" 0 1 2>/dev/null | grep ALT_COST)
        else
            out=$(LS_Q4_SPLIT_VERIFY=1 WFP_NCTX=4096 WFP_OUTMAX=4 WFP_CALIB=1 timeout 600 "$R/verify-cost" "$m" 3 "$p" 2>/dev/null | grep ALT_COST)
        fi
        echo "COST pass=$pass arm=$p $out"
    done
done | tee "$log/costs.log"
python3 "$R/abba.py"
echo "HO_DONE rc=$?"
