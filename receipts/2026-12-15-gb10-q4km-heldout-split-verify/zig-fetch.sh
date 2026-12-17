#!/usr/bin/env bash
# Pinned zig 0.17.1 (AGENTS.md) into the run dir; Spark's ~/.local/bin/zig is 0.17.0.
set -euo pipefail
R=$HOME/scratch/agent-q4ho
url=https://ziglang.org/download/0.17.1/zig-aarch64-linux-0.17.1.tar.xz
sha=a1546d5646eb184437918d6635ca6b762a0e889eac09cef720ee7a1ed3fe7795
cd "$R"
[ -f zig.tar.xz ] || curl -fsSL -o zig.tar.xz "$url"
echo "$sha  zig.tar.xz" | sha256sum -c -
mkdir -p zig-0.17.1
tar -xJf zig.tar.xz -C zig-0.17.1 --strip-components=1
"$R/zig-0.17.1/zig" version
