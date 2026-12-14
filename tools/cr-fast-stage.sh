#!/bin/bash
# cr-fast-stage.sh — stage the cached splice runtime on a CloudRift/SSH Linux VM.
# Public model weights are pulled on the VM from Hugging Face; private code/weights
# are never sent to a public host. Termination remains the caller's mandatory step.
set -euo pipefail

SELF_DIR=$(cd "$(dirname "$0")" && pwd)
CR_PUSH=${CR_PUSH:-"$SELF_DIR/cr-push.sh"}
STREAMS=8
REMOTE_DIR=/tmp/splice-fast-stage
HOST=
BUNDLE=
SRC_TGZ=
SSH_OPTS=${SSH_OPTS:-}
MODELS=()

usage() {
  cat <<'USAGE'
Usage: cr-fast-stage.sh -H USER@HOST -b BUNDLE_DIR [options]

Options:
  -H USER@HOST          SSH target for the ephemeral VM (required)
  -b BUNDLE_DIR         runtime bundle dir: setup.sh, bin/, lib/, scripts/ (required)
  -r REMOTE_DIR         remote stage dir (default: /tmp/splice-fast-stage)
  -n STREAMS            parallel upload streams for cr-push.sh (default: 8)
  -s SRC_TGZ            optional patched llama.cpp source tarball for CUDA build
  -m REPO:FILE[:DEST]   pull public HF GGUF on the VM; repeatable
                        DEST defaults to models/FILE
  -h                    this help

Environment:
  SSH_OPTS              extra ssh/scp options split by the shell (optional)
  HF_TOKEN              optional public-HF token, only sent to the VM download call

Example:
  cr-fast-stage.sh -H user@vm -b /path/to/splice-runtime \
    -m 'Qwen/Qwen3-8B-GGUF:Qwen3-8B-Q4_K_M.gguf' \
    -m 'Qwen/Qwen3-0.6B-GGUF:Qwen3-0.6B-Q8_0.gguf'
USAGE
}

while [ $# -gt 0 ]; do
  case "$1" in
    -H) HOST=$2; shift 2 ;;
    -b) BUNDLE=$2; shift 2 ;;
    -r) REMOTE_DIR=$2; shift 2 ;;
    -n) STREAMS=$2; shift 2 ;;
    -s) SRC_TGZ=$2; shift 2 ;;
    -m) MODELS+=("$2"); shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[ -n "$HOST" ] || { echo "missing -H USER@HOST" >&2; exit 2; }
[ -n "$BUNDLE" ] || { echo "missing -b BUNDLE_DIR" >&2; exit 2; }
[ -d "$BUNDLE" ] || { echo "bundle dir not found: $BUNDLE" >&2; exit 2; }
for f in setup.sh bin/splice-core bin/ls-worker-llamacpp bin/worker-env.sh; do
  [ -e "$BUNDLE/$f" ] || { echo "bundle missing $f" >&2; exit 2; }
done
[ -d "$BUNDLE/lib" ] || { echo "bundle missing lib/" >&2; exit 2; }
[ -x "$CR_PUSH" ] || { echo "cr-push helper not executable: $CR_PUSH" >&2; exit 2; }
[ -z "$SRC_TGZ" ] || [ -f "$SRC_TGZ" ] || { echo "source tarball not found: $SRC_TGZ" >&2; exit 2; }

read -r -a SSH_ARGS <<< "$SSH_OPTS"
T0=$(date +%s)
TMP=$(mktemp --suffix=.tgz)
trap 'rm -f "$TMP"' EXIT
TAR_ITEMS=(setup.sh bin lib)
[ -d "$BUNDLE/scripts" ] && TAR_ITEMS+=(scripts)
tar -C "$BUNDLE" -czf "$TMP" "${TAR_ITEMS[@]}"

printf 'stage: bundle=%s host=%s remote=%s streams=%s\n' "$BUNDLE" "$HOST" "$REMOTE_DIR" "$STREAMS"
"$CR_PUSH" -n "$STREAMS" "$TMP" "$HOST:$REMOTE_DIR/runtime.tgz" "${SSH_ARGS[@]}"
REMOTE_SETUP_ARG=
if [ -n "$SRC_TGZ" ]; then
  "$CR_PUSH" -n "$STREAMS" "$SRC_TGZ" "$HOST:$REMOTE_DIR/src.tgz" "${SSH_ARGS[@]}"
  REMOTE_SETUP_ARG="$REMOTE_DIR/src.tgz"
fi

QREMOTE=$(printf '%q' "$REMOTE_DIR")
QSRC=$(printf '%q' "$REMOTE_SETUP_ARG")
QMODELS=$(printf '%q ' "${MODELS[@]}")
ssh "${SSH_ARGS[@]}" "$HOST" "bash -s" <<REMOTE
set -euo pipefail
REMOTE_DIR=$QREMOTE
SRC_ARG=$QSRC
MODELS=($QMODELS)
mkdir -p "\$REMOTE_DIR/runtime" "\$REMOTE_DIR/models"
LDD_OUT=\$(mktemp)
trap 'rm -f "\$LDD_OUT"' EXIT
tar -xzf "\$REMOTE_DIR/runtime.tgz" -C "\$REMOTE_DIR/runtime"
if [ -n "\$SRC_ARG" ]; then
  "\$REMOTE_DIR/runtime/setup.sh" "\$SRC_ARG"
else
  "\$REMOTE_DIR/runtime/setup.sh"
fi
export LD_LIBRARY_PATH="\$REMOTE_DIR/runtime/lib:\${LD_LIBRARY_PATH:-}"
for f in "\$REMOTE_DIR/runtime/bin/splice-core" "\$REMOTE_DIR/runtime/bin/ls-worker-llamacpp"; do
  test -x "\$f"
  ldd "\$f" | tee "\$LDD_OUT" >/dev/null
  ! grep -q 'not found' "\$LDD_OUT"
done
for spec in "\${MODELS[@]}"; do
  repo=\${spec%%:*}
  rest=\${spec#*:}
  file=\${rest%%:*}
  if [ "\$rest" = "\$file" ]; then
    dest="\$REMOTE_DIR/models/\$file"
  else
    dest=\${rest#*:}
  fi
  mkdir -p "\$(dirname "\$dest")"
  if [ ! -s "\$dest" ]; then
    if [ -n "\${HF_TOKEN:-}" ]; then
      printf 'header = "Authorization: Bearer %s"\n' "\$HF_TOKEN" | \
        curl -fL --retry 3 --retry-delay 2 -K - -o "\$dest" \
          "https://huggingface.co/\$repo/resolve/main/\$file?download=true"
    else
      curl -fL --retry 3 --retry-delay 2 -o "\$dest" \
        "https://huggingface.co/\$repo/resolve/main/\$file?download=true"
    fi
  fi
  test -s "\$dest"
done
sha256sum "\$REMOTE_DIR/runtime/bin/splice-core" "\$REMOTE_DIR/runtime/bin/ls-worker-llamacpp"
printf 'remote runtime ready: %s\n' "\$REMOTE_DIR/runtime"
REMOTE

printf 'fast-stage complete in %ss\n' "$(( $(date +%s) - T0 ))"
