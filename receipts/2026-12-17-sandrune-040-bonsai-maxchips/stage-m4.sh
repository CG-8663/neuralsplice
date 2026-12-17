#!/usr/bin/env bash
# wFY sandrune v0.4.0 leg 2 on m4-max-16: clone, build, download model, record identity.
# Same inputs as leg 1. This host has no vulkaninfo, ninja or hf CLI; none is installed: cmake falls back to
# its Makefile generator, the model comes by curl, and the tool's roofline note is skipped without vulkaninfo.
set -euo pipefail
# lab exec runs as root: pin the working path instead of trusting $HOME, and record who/where we are.
W=${WFY_WORK:-/var/tmp/wfy-sandrune-040}
TAG=v0.4.0
EXPECT=0988f87195ce
REPO=https://github.com/KyaniteLabs/SandRunes
MODEL_REPO=prism-ml/Bonsai-27B-gguf
MODEL_FILE=Bonsai-27B-Q1_0.gguf
ASAHIIcd=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json

mkdir -p "$W"/{logs,model}
cd "$W"

{
  echo "utc_start=$(date -u +%FT%TZ) who=$(id -un) work=$W"
  echo "host=$(hostname) kernel=$(uname -r) boot_id=$(cat /proc/sys/kernel/random/boot_id)"
  echo "disk_free_before=$(df -BG --output=avail / | tail -n 1 | tr -dc '0-9')G"
  echo "mesa=$(pacman -Q mesa-aurora 2>/dev/null | tr -s ' ')"
} | tee logs/identity.txt

if [ ! -d src/.git ]; then
  git clone --quiet --depth 1 --branch "$TAG" "$REPO" src 2>&1 | grep -v -E 'detached HEAD|advice|git switch|^$|^Note:|^warning: refs|^You are in|^changes|^state|^If you|^  git sw|^or undo|^Turn off|^On this' || true
fi
cd src
HEAD=$(git rev-parse HEAD)
echo "head=$HEAD expect=$EXPECT tag=$(git describe --tags --exact-match 2>/dev/null || echo none) dirty=$(git status --porcelain | wc -l)" | tee -a ../logs/identity.txt
case "$HEAD" in "$EXPECT"*) ;; *) echo "REFUSE: unexpected commit $HEAD"; exit 3 ;; esac
cd ..

# This Mac has no system SPIRV-Headers package. Fetch the header-only repo into scratch and hand CMake its
# prefix; nothing is installed on the host. Pinned to the tag Arch's spirv-headers 1.4.363.0 packaging uses.
if [ ! -d deps/SPIRV-Headers/.git ]; then
  git clone --quiet --depth 1 --branch vulkan-sdk-1.4.363.0 https://github.com/KhronosGroup/SPIRV-Headers.git deps/SPIRV-Headers 2>&1 | tail -n 1 || true
fi
echo "spirv_headers=$(git -C deps/SPIRV-Headers rev-parse --short HEAD 2>/dev/null) tag=$(git -C deps/SPIRV-Headers describe --tags --exact-match 2>/dev/null)" | tee -a logs/identity.txt
# find_package(SPIRV-Headers CONFIG) needs a CMake config, which the upstream headers do not ship (Arch's package
# adds one). Lay the headers out as a prefix and add the two small config files written for this run.
P=deps/spirv-prefix
mkdir -p "$P/share/cmake/SPIRV-Headers"
rm -rf "$P/include" && ln -s "$W/deps/SPIRV-Headers/include" "$P/include"
cp "$W/SPIRV-HeadersConfig.cmake" "$W/SPIRV-HeadersConfigVersion.cmake" "$P/share/cmake/SPIRV-Headers/"
sha256sum "$W/SPIRV-HeadersConfig.cmake" "$W/SPIRV-HeadersConfigVersion.cmake" | tee logs/spirv-config-sha256.txt | cut -c1-100
cmake -B build-sandrune -S src -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=ON \
  -DCMAKE_PREFIX_PATH="$W/$P" > logs/cmake-configure.log 2>&1
cmake --build build-sandrune -j 10 > logs/cmake-build.log 2>&1
grep -q "Configuring done" logs/cmake-configure.log || { echo "REFUSE: cmake configure failed"; tail -n 8 logs/cmake-configure.log; exit 5; }
echo "build_rc=0 bin=$(ls build-sandrune/bin/llama-bench 2>/dev/null || echo MISSING)" | tee -a logs/identity.txt

if [ ! -s "model/$MODEL_FILE" ]; then
  curl -fL --retry 3 -sS -o "model/$MODEL_FILE" "https://huggingface.co/$MODEL_REPO/resolve/main/$MODEL_FILE" 2>> logs/model-download.log
fi
sha256sum "model/$MODEL_FILE" | tee logs/model-sha256.txt
case "$(cut -c1-64 logs/model-sha256.txt)" in 17ef842e47450caeb8eaa3ebfbbab5d2f2278b62b79be107985fb69a2f819aa0) ;; *) echo "REFUSE: model sha256 mismatch"; exit 4 ;; esac
echo "model_bytes=$(stat -c %s "model/$MODEL_FILE")" | tee -a logs/model-sha256.txt

sha256sum src/tools/sandrune/sandrune build-sandrune/bin/llama-bench build-sandrune/bin/lib*ggml-vulkan* 2>/dev/null | tee logs/binary-sha256.txt | cut -c1-110

# Device proof without vulkaninfo: ask llama-bench itself which device it will use.
VK_DRIVER_FILES=$ASAHIIcd ./build-sandrune/bin/llama-bench --list-devices > logs/list-devices.txt 2>&1 || true
grep -i -E 'Apple|Vulkan|NVIDIA|not found|error' logs/list-devices.txt | sort -u | head -n 5
echo "utc_end=$(date -u +%FT%TZ) disk_free_after=$(df -BG --output=avail / | tail -n 1 | tr -dc '0-9')G" | tee -a logs/identity.txt
echo STAGE-DONE
# Run the bench pairs in the same detached job: the GPU work starts as soon as the build lands.
bash "$W/bench-m4.sh" >> logs/bench-run.log 2>&1 || echo "BENCH-FAILED rc=$?" >> logs/bench-run.log
echo "JOB-DONE $(date -u +%FT%TZ)"
