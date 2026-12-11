#!/usr/bin/env bash

set -euo pipefail
umask 022
MODE="${1:-run}"
case "$MODE" in preflight|run|eval-resume) ;; *) echo 'Usage: bash launcher.sh [preflight|run|eval-resume]' >&2; exit 2 ;; esac
[[ $# -le 1 ]] || { echo 'Unexpected extra arguments' >&2; exit 2; }
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CODE="$REPO/artifacts/launch_bundles/libero_trainseed44_eval3_20260912_r1/code"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$CODE:$CODE/src"
[[ "$MODE" != preflight ]] || export CUDA_VISIBLE_DEVICES=''
exec /data/user/mask3dimagewam/.target3d_venv/bin/python \
  "$CODE/scripts/analysis/libero_trainseed44_eval3_20260912.py" imagewam "$MODE"
