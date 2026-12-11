#!/usr/bin/env bash

set -euo pipefail
umask 022
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE="${1:-preflight}"
case "$MODE" in preflight|run|resume) ;; *) echo 'Usage: bash launcher.sh [preflight|run|resume]' >&2; exit 2 ;; esac
[[ $# -le 1 ]] || { echo 'No extra seed/method options are accepted' >&2; exit 2; }
export PYTHONPATH="$REPO:$REPO/src"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
[[ "$MODE" != preflight ]] || export CUDA_VISIBLE_DEVICES=''
cd "$REPO"
exec /data/user/mask3dimagewam/.target3d_venv/bin/python \
  scripts/analysis/eval_libero_gt3d_seed42_20260912.py "$MODE"
