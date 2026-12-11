#!/usr/bin/env bash
set -euo pipefail
umask 022
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/../.."
export PYTHONPATH="${PWD}:${PWD}/src"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /data/user/mask3dimagewam/.target3d_venv/bin/python \
  scripts/analysis/resume_mask_imagewam_seed42_8gpu_20260915.py "${1:-run}"
