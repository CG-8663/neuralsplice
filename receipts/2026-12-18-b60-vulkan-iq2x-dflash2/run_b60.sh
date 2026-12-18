#!/usr/bin/env bash
# Run vk_dflash2_abba.py on the Arc Pro B60 only (Intel ICD pinned, device 0), holding a GPU lock.
# usage: VK_SERVER=... VK_MODEL=... VK_DRAFT=... VK_PROMPTS=... VK_OUT=... bash run_b60.sh
# Optional: VK_ORDER (default plain,spec,spec,plain), VK_NMAX (4), VK_MAXTOK (96), VK_PORT, GPU_LOCK.
# Add GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_FREQUENCY=12 for the per-op timing table.
set -u
: "${VK_SERVER:?}" "${VK_MODEL:?}" "${VK_DRAFT:?}" "${VK_PROMPTS:?}" "${VK_OUT:?}"
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/intel_icd.json
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
export GGML_VK_VISIBLE_DEVICES=0 GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
exec 9>>"${GPU_LOCK:-/tmp/b60-gpu.lock}"
flock -x 9
python3 "$(dirname "$0")/vk_dflash2_abba.py"
