#!/bin/bash
# wAY NS-MLX Qwen4-35B-A3B MTP bench driver (jw16, prod omarchy-mlx venv).
set -uo pipefail
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
export HF_HUB_OFFLINE=1
export PYTHONPATH=/home/joshuawarren/scratch/wAY-ns-mlx/pylibs
PY=/usr/lib/omarchy-mlx/venv/bin/python
B=/home/joshuawarren/scratch/wAY-ns-mlx/bench
$PY $B/mlx_qwen4_mtp_bench.py \
  --model /mnt/ergo-weights/models/Qwen4-35B-A3B-oQ4e-mtp \
  --panel $B/panel-prompts.json \
  --gen 192 --ks 1,2,3 --out $B/receipt.json
