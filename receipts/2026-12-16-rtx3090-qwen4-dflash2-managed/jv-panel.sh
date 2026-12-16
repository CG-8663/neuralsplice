#!/usr/bin/env bash
# RTX 3090: live managed gate (K=7, chained VERIFY blocks) then #106's 12-prompt panel (S0 S1, 4 ABBA pairs, S2).
# Co-resident with the production qmd (never stopped). Refuse unless the 3090 has >= 18 GiB free; sample the card every second.
set -uo pipefail
[[ $(hostname) == jarvis-ml ]] || exit 9
export R=$HOME/scratch/opus-ns-3090-apple
export MODEL=${MODEL:-/opt/jarvis-ml/fast/wFE-qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}
export DRAFT=$R/models/dflash2-Q8_0.gguf
export LLAMA_BUILD=$R/llama-v/build EXPECT_DEVICE="RTX 3090" STOCK_MIB_MIN=12000 PAIRS=${PAIRS:-4} SPEC_K=${SPEC_K:-4} CUDA_VISIBLE_DEVICES=0
N=$R/ns/layer-splice/native
O=$R/out/panel-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$O"
exec 9>/tmp/opus-ns-3090.lock; flock -n 9 || { echo LOCKED; exit 4; }
read -r gpu cc free <<< "$(nvidia-smi --query-gpu=name,compute_cap,memory.free --format=csv,noheader,nounits | awk -F ', *' '{print ($1=="NVIDIA GeForce RTX 3090")?"3090":"other", $2, $3}')"
[[ $gpu == 3090 && $cc == 8.6 && $free -ge 18432 ]] || { echo "REFUSED gpu=$gpu cc=$cc free=$free"; exit 3; }
mkdir -p "$R/llama-s/build"; ln -sfn "$HOME/scratch/wFE-ampere.oAkNXPwd/stock-bin" "$R/llama-s/build/bin"
{ date -u +%FT%TZ; cat /proc/sys/kernel/random/boot_id; uptime; nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv; } > "$O/pre.txt"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 1 > "$O/gpu.csv" 2>&1 &
smi=$!; trap 'kill $smi 2>/dev/null; wait $smi 2>/dev/null' EXIT
if [[ ${SKIP_LIVE:-0} != 1 ]]; then
    (cd "$N" && timeout 3000 "$HOME/.venv-openjev/bin/python" test_managed_live.py "$MODEL" --draft-spec draft-dflash2 --draft-model "$DRAFT" \
        --n-gpu-layers 99 --n-ctx 4096 --k 7 --n 128 -- --draft-n-max 7 --draft-chain) > "$O/managed-live.log" 2>&1; rc=$?
    echo "LIVE rc=$rc"; grep -a -E '^prompt|^drive|^door|^PASS|Error|assert' "$O/managed-live.log" | tail -12
    [ $rc -eq 0 ] || { tail -30 "$O/managed-live.log"; echo STOPPED; exit 1; }
fi
python3 "$R/ns/receipts/2026-12-16-gb10-dflash2-base-quiet/panel.py" > "$O/panel.out" 2>&1; rc=$?
echo "PANEL rc=$rc"; grep -a -e '^RECEIPT' -e '^REFERENCE' -e Error "$O/panel.out" | tail -5
mv "$(ls -dt "$R"/panel-*/ | head -1)" "$O/run" 2>/dev/null
echo "OUT=$O"
