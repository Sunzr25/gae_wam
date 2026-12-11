#!/usr/bin/env bash

set -euo pipefail
umask 022
MODE="${1:-preflight}"
case "$MODE" in preflight|run|resume) ;; *) echo 'Usage: bash launcher.sh [preflight|run|resume]' >&2; exit 2 ;; esac
[[ $# -le 1 ]] || exit 2
CODE=/data/user/mask3dimagewam/maskimagewam/artifacts/launch_bundles/libero_mask_imagewam_eval_20260915_r1/code
export PYTHONPATH="$CODE:$CODE/src" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
[[ "$MODE" != preflight ]] || export CUDA_VISIBLE_DEVICES=''
cd "$CODE"
exec /data/user/mask3dimagewam/.target3d_venv/bin/python scripts/analysis/eval_libero_mask_imagewam_20260915.py "$MODE" --seed 42
