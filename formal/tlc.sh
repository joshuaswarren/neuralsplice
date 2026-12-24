#!/usr/bin/env bash
# Run TLC from the pinned TLA+ tools release: tlc.sh [TLC options] SPEC.tla
set -euo pipefail

version=1.8.0
sha256=b6cd3c359d6b9f5ee8af6699fb8e0e87606cbbff644954fbe79fd8f4b68da6f7
jar=${TLA2TOOLS_JAR:-${XDG_CACHE_HOME:-$HOME/.cache}/tla2tools/$version/tla2tools.jar}

if [[ ! -f $jar ]]; then
    # Per-invocation part file: under pytest -n auto every worker used to
    # download into the SAME $jar.part, so workers hashed each other's
    # mid-write bytes (pin mismatch) or found the file already mv'd away
    # (.part: No such file or directory) on any cold cache. Each worker
    # now downloads and verifies its own file; the mv into place is
    # atomic and the content is identical (same pinned release), so the
    # last writer wins with correct bytes. Seen on a cold cache
    # 2026-12-23 (3 of 4 formal tests failed in one parallel run).
    mkdir -p "$(dirname "$jar")"
    part="$jar.part.$$"
    curl -fsSL -o "$part" "https://github.com/tlaplus/tlaplus/releases/download/v$version/tla2tools.jar"
    actual=$(shasum -a 256 "$part" | cut -d ' ' -f 1)
    if [[ $actual != "$sha256" ]]; then
        echo "tla2tools.jar sha256 $actual does not match the pinned $sha256" >&2
        rm -f "$part"
        exit 1
    fi
    mv "$part" "$jar"
fi

exec java -XX:+UseParallelGC -cp "$jar" tlc2.TLC -workers auto -cleanup "$@"
