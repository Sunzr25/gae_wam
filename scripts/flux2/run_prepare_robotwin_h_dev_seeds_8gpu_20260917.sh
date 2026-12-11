#!/usr/bin/env bash

set -euo pipefail
umask 022
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON=/data/user/mask3dimagewam/.target3d_venv/bin/python
MODE="${1:-run}"
PARENT=/data/user/mask3dimagewam/runs/robotwin-h-dev-eval-20260917
case "$MODE" in preflight|run) ;; *) echo 'Use preflight or run' >&2; exit 2 ;; esac
[[ -d "$PARENT" && -w "$PARENT" && -x "$PARENT" ]] || { echo "Output parent not writable: $PARENT" >&2; exit 2; }
if [[ "$MODE" == run ]]; then
  OUTPUT="$PARENT/shared-seeds-v1"
else
  WORK="$(mktemp -d "$PARENT/seed-preflight-XXXXXXXX")"
  chmod 755 "$WORK"
  OUTPUT="$WORK/panel"
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$REPO:$REPO/src"
CUDA_VISIBLE_DEVICES='' "$PYTHON" "$REPO/scripts/analysis/prepare_robotwin_h_dev_seeds_20260917.py" prepare --output "$OUTPUT"
if [[ "$MODE" == preflight ]]; then exit 0; fi
CACHE="$(mktemp -d /tmp/robotwin-h-dev-seeds-XXXXXXXX)"
source "$REPO/scripts/flux2/robotwin_h_dev_runtime_20260917.sh"
echo "[expert-seeds] output=$OUTPUT cache=$CACHE GPUs=$CUDA_VISIBLE_DEVICES"
"$PYTHON" "$REPO/scripts/analysis/prepare_robotwin_h_dev_seeds_20260917.py" run --output "$OUTPUT"
