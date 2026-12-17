#!/usr/bin/env bash
# agent sandrune v0.4.0 leg 1 on m1max-host-linux: clone, build, download model, record identity.
# Everything lives under $W and is removed at the end. No system package, no ICD change.
set -euo pipefail
W=$HOME/scratch/agent-sandrune-040
TAG=v0.4.0
EXPECT=0988f87195ce
REPO=https://github.com/KyaniteLabs/SandRunes
MODEL_REPO=prism-ml/Bonsai-27B-gguf
MODEL_FILE=Bonsai-27B-Q1_0.gguf
ASAHIIcd=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json

mkdir -p "$W"/{logs,model}
cd "$W"

{
  echo "utc_start=$(date -u +%FT%TZ)"
  echo "host=$(hostname) kernel=$(uname -r) boot_id=$(cat /proc/sys/kernel/random/boot_id)"
  echo "disk_free_before=$(df -BG --output=avail / | tail -n 1 | tr -dc '0-9')G"
} | tee logs/identity.txt

if [ ! -d src/.git ]; then
  git clone --quiet --depth 1 --branch "$TAG" "$REPO" src
fi
cd src
HEAD=$(git rev-parse HEAD)
echo "head=$HEAD expect=$EXPECT tag=$(git describe --tags --exact-match 2>/dev/null || echo none) dirty=$(git status --porcelain | wc -l)" | tee -a ../logs/identity.txt
case "$HEAD" in "$EXPECT"*) ;; *) echo "REFUSE: unexpected commit $HEAD"; exit 3 ;; esac
cd ..

# Build. Compile only; no GPU is touched.
cmake -B build-sandrune -S src -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=ON > logs/cmake-configure.log 2>&1
cmake --build build-sandrune -j 8 > logs/cmake-build.log 2>&1
echo "build_rc=0 bin=$(ls build-sandrune/bin/llama-bench 2>/dev/null || echo MISSING)" | tee -a logs/identity.txt

# Model.
if [ ! -s "model/$MODEL_FILE" ]; then
  hf download "$MODEL_REPO" "$MODEL_FILE" --local-dir model > logs/model-download.log 2>&1 \
    || curl -fL --retry 3 -o "model/$MODEL_FILE" "https://huggingface.co/$MODEL_REPO/resolve/main/$MODEL_FILE" 2>> logs/model-download.log
fi
sha256sum "model/$MODEL_FILE" | tee logs/model-sha256.txt
echo "model_bytes=$(stat -c %s "model/$MODEL_FILE")" | tee -a logs/model-sha256.txt

# Tool and source hashes for the manifest.
sha256sum src/tools/sandrune/sandrune build-sandrune/bin/llama-bench build-sandrune/bin/lib*ggml-vulkan* 2>/dev/null | tee logs/binary-sha256.txt | cut -c1-110

# Proof of device under the pin.
VK_DRIVER_FILES=$ASAHIIcd vulkaninfo --summary > logs/vulkaninfo-asahi-summary.txt 2>&1 || true
grep -E 'deviceName|driverInfo|apiVersion' logs/vulkaninfo-asahi-summary.txt | sort -u | head -n 4
echo "utc_end=$(date -u +%FT%TZ) disk_free_after=$(df -BG --output=avail / | tail -n 1 | tr -dc '0-9')G" | tee -a logs/identity.txt
echo STAGE-DONE
