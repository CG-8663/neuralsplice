#!/usr/bin/env bash
# Renders Cargo.toml with the pinned bare-model path dep from $BARE_SRC
# (GB10 host only; the committed manifest builds everywhere without CUDA).
# Usage: BARE_SRC=<host bare-engine checkout> ./configure.sh
set -euo pipefail
: "${BARE_SRC:?BARE_SRC must point at thefullctx/bare-engine @ 357802b}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PIN="357802b26c442d79db36842902e8b719c1931dea"
# rev-parse works for checkouts AND worktrees (where .git is a file, not a
# dir); refusing only on a hard git failure keeps worktree hosts honest.
if ! head_sha="$(git -C "$BARE_SRC" rev-parse HEAD 2>/dev/null)"; then
  echo "bare-worker: refusing BARE_SRC $BARE_SRC: not a git checkout of the pinned repo" >&2
  exit 1
fi
if [ "$head_sha" != "$PIN" ]; then
  echo "bare-worker: refusing BARE_SRC $BARE_SRC: HEAD $head_sha is not the pinned $PIN" >&2
  exit 1
fi
cp "$HERE/Cargo.live.toml" "$HERE/Cargo.toml"
sed -i "s|@BARE_SRC@|${BARE_SRC}|g" "$HERE/Cargo.toml"
echo "bare-worker: live manifest rendered against $BARE_SRC"
