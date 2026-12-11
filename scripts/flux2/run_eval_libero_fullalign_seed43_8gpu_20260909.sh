#!/usr/bin/env bash
set -euo pipefail
umask 022
cd /data/user/mask3dimagewam/maskimagewam
export PYTHONPATH="$PWD:$PWD/src"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /data/user/mask3dimagewam/.target3d_venv/bin/python \
  scripts/analysis/eval_libero_fullalign_seed43_20260909.py "${1:-preflight}"
