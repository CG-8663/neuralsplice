#!/usr/bin/env bash
# Run TLC from the pinned TLA+ tools release: tlc.sh [TLC options] SPEC.tla
set -euo pipefail

version=1.8.0
sha256=b6cd3c359d6b9f5ee8af6699fb8e0e87606cbbff644954fbe79fd8f4b68da6f7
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
