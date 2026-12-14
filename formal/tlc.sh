#!/usr/bin/env bash
# Run TLC from the pinned TLA+ tools release: tlc.sh [TLC options] SPEC.tla
set -euo pipefail

version=1.8.0
sha256=a44d1d017b5f3c3c3e55434793e4ab35e740d08f3da2327b4733a184f90ed8b6
jar=${TLA2TOOLS_JAR:-${XDG_CACHE_HOME:-$HOME/.cache}/tla2tools/$version/tla2tools.jar}

if [[ ! -f $jar ]]; then
    mkdir -p "$(dirname "$jar")"
    curl -fsSL -o "$jar.part" "https://github.com/tlaplus/tlaplus/releases/download/v$version/tla2tools.jar"
    actual=$(shasum -a 256 "$jar.part" | cut -d ' ' -f 1)
    if [[ $actual != "$sha256" ]]; then
        echo "tla2tools.jar sha256 $actual does not match the pinned $sha256" >&2
        rm -f "$jar.part"
        exit 1
    fi
    mv "$jar.part" "$jar"
fi

exec java -XX:+UseParallelGC -cp "$jar" tlc2.TLC -workers auto -cleanup "$@"
