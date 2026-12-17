#!/usr/bin/env bash
# RTX 3090: Qwen4 split VERIFY exactness (every logit vs serial; widths to 4 and to 9; ring rollbacks) and W-row cost.
# Co-resident with the production qmd (never stopped). Refuse unless the 3090 has >= 18 GiB free; sample the card every second.
set -uo pipefail
[[ $(hostname) == rtx3090-host ]] || exit 9
R=$HOME/scratch/opus-ns-3090-apple
M=${MODEL:-/opt/rtx3090-host/fast/agent-qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}
N=$R/ns/layer-splice/native
O=$R/out/exact-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$O"
exec 9>opus-ns-3090.lock; flock -n 9 || { echo LOCKED; exit 4; }
read -r gpu cc free <<< "$(nvidia-smi --query-gpu=name,compute_cap,memory.free --format=csv,noheader,nounits | awk -F ', *' '{print ($1=="NVIDIA GeForce RTX 3090")?"3090":"other", $2, $3}')"
[[ $gpu == 3090 && $cc == 8.6 && $free -ge 18432 ]] || { echo "REFUSED gpu=$gpu cc=$cc free=$free"; exit 3; }
{ date -u +%FT%TZ; cat /proc/sys/kernel/random/boot_id; ls -l "$M"; nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv; } > "$O/pre.txt"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 1 > "$O/gpu.csv" 2>&1 &
smi=$!; trap 'kill $smi 2>/dev/null' EXIT
export CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=$R/llama-v/build/bin
for mode in plain --ngram8 --resident; do
    a=(); [ "$mode" = plain ] || a=("$mode")
    log=$O/exact-${mode#--}.log
    LS_Q4_SPLIT_VERIFY=1 timeout 1500 nice -n 5 "$N/test_cuda_verify" "$M" "${a[@]}" > "$log" 2>&1; echo "rc=$?" >> "$log"
    echo "== $mode"; grep -a -e "bit-identical" -e "^FAIL" -e "rc=" "$log" | head -24
done
for split in 1 0; do
    LS_Q4_SPLIT_VERIFY=$split timeout 900 "$R/verify-cost" "$M" 3 > "$O/cost-split$split.log" 2>&1; echo "rc=$?" >> "$O/cost-split$split.log"
    echo "== cost split=$split"; grep -a -e VERIFY_COST -e rc= "$O/cost-split$split.log"
done
echo "peak_used_mib=$(cut -d, -f2 "$O/gpu.csv" | tr -dc '0-9\n' | sort -n | tail -1)"
echo "OUT=$O"
