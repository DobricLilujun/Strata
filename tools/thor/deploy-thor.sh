#!/usr/bin/env bash
# Push the Strata sources + the Thor strata-hy4 package (+ optionally model files) from the
# aarch64 CUDA 13 build host (a DGX Spark) to the Jetson AGX Thor.  Run ON the build host.
#
#   THOR=<ssh alias or user@host> tools/thor/deploy-thor.sh
#   THOR=thor tools/thor/deploy-thor.sh --models IQ3_S     # also rsync that model folder
set -euo pipefail

THOR=${THOR:?set THOR to the Thor, e.g. THOR=thor or THOR=user@host}
DEST=${DEST:-strata-thor}
MODELS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --models) shift; while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do MODELS+=("$1"); shift; done ;;
    --host)   THOR=$2; shift 2 ;;
    --dest)   DEST=$2; shift 2 ;;
    *) echo "unknown argument: $1"; exit 1 ;;
  esac
done

ssh "$THOR" "mkdir -p ~/$DEST/Strata"
for d in engine terminal tools docs; do
  rsync -a --delete \
    --exclude 'build-*' --exclude '__pycache__' --exclude '.git' \
    "$d/" "$THOR:$DEST/Strata/$d/"
done

if [ -d out/thor ]; then
  ssh "$THOR" "mkdir -p ~/.local/share/strata/components/shapes/hy4/engine"
  rsync -a --checksum out/thor/ "$THOR:~/.local/share/strata/components/shapes/hy4/engine/"
  echo "hy4 package pushed to ~/.local/share/strata/components/shapes/hy4/engine/"
fi

DATA=${STRATA_DATA:-$HOME/.local/share/strata/Strata-data}
for m in ${MODELS[@]+"${MODELS[@]}"}; do
  echo "rsync model $m (~$(du -sh "$DATA/models/$m" 2>/dev/null | cut -f1))"
  rsync -a --info=progress2 "$DATA/models/$m" "$THOR:~/.local/share/strata/Strata-data/models/"
done

LOG=/tmp/thor-spec-$(date +%s).log
ssh "$THOR" "cd ~/$DEST/Strata && bash tools/thor/spec.sh" | tee "$LOG"
echo "spec saved to $LOG"
