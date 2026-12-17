#!/usr/bin/env bash
# GB10 DFlash2 managed-decode panel, run half. Stops on the first failed gate.
#   run.sh [exact] [live] [panel]     default: all three, in that order
# exact: test_cuda_verify trio (split VERIFY rows and ring rollbacks bit-identical on this target)
# live:  test_managed_live.py (drafter-free serial worker vs MANAGED, K=0, plain, rollback, drive, door)
# panel: abba.py (stock llama-server vs plain worker vs managed worker, ABBA)
set -u
R=${R:-$HOME/scratch/agent-ns-proof2}
native=$R/ns/layer-splice/native
m=${MODEL:-$HOME/models/gguf/Swift-Qwen4-35B-A3B-g31-Q4_K_M.gguf}
d=${DRAFT:-$HOME/scratch/agent-q4/dflash2-Q8_0.gguf}
log=$R/logs
export CUDA_VISIBLE_DEVICES=0 LLAMA_BUILD=$R/llama-v/build-ls
# The receipt run sets no LS_* flag. A tuning run may; say which so the log shows it.
echo "ENV LS_Q4_SPLIT_VERIFY=${LS_Q4_SPLIT_VERIFY-unset} B_ENV=${B_ENV-unset} NO_PIN=${NO_PIN-unset}"
steps=${*:-exact live panel}
avail_gb() { awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo; }
[ "$(avail_gb)" -ge 42 ] || { echo "RUN_REFUSED MemAvailable=$(avail_gb)GB < 42"; exit 3; }
# NO_PIN=1 skips the binary pin while build.sh is still running (tuning only).
[ -n "${NO_PIN-}" ] || (cd "$R" && sha256sum -c logs/runtime.sha256 > /dev/null) || { echo RUNTIME_CHANGED; exit 1; }
nvidia-smi --query-gpu=name,utilization.gpu --format=csv,noheader
for step in $steps; do
    case $step in
    exact)
        for mode in "" --ngram8 --resident; do
            LS_Q4_SPLIT_VERIFY=1 timeout 1200 "$native/test_cuda_verify" "$m" $mode > "$log/exact${mode}.log" 2>&1; rc=$?
            echo "EXACT ${mode:-plain} rc=$rc"; grep -E 'bit-identical|^FAIL|GGML_ASSERT' "$log/exact${mode}.log" | head -4
            [ $rc -eq 0 ] || { echo STOPPED; exit 1; }
        done ;;
    live)
        (cd "$native" && timeout 3000 python3 test_managed_live.py "$m" --draft-spec draft-dflash2 --draft-model "$d" \
            --n-gpu-layers 99 --n-ctx 4096 --k 3 --n 128) > "$log/managed-live.log" 2>&1; rc=$?
        echo "LIVE rc=$rc"; grep -E '^prompt|^drive|^door|^PASS|Error|assert' "$log/managed-live.log" | tail -12
        [ $rc -eq 0 ] || { tail -30 "$log/managed-live.log"; echo STOPPED; exit 1; } ;;
    panel)
        MODEL=$m DRAFT=$d python3 "$R/ns/receipts/2026-12-15-gb10-dflash2-managed-decode/abba.py"; rc=$?
        echo "PANEL rc=$rc"; [ $rc -eq 0 ] || { echo STOPPED; exit 1; } ;;
    *) echo "unknown step $step"; exit 2 ;;
    esac
done
echo RUN_DONE
