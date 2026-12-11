#!/usr/bin/env bash

set -euo pipefail
umask 022
MODE="${1:-preflight}"
[[ $# -le 1 ]] || { echo 'Usage: bash launcher.sh [preflight|run]' >&2; exit 2; }
case "$MODE" in preflight|run) ;; *) echo 'Usage: bash launcher.sh [preflight|run]' >&2; exit 2 ;; esac
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$REPO:$REPO/src"
[[ "$MODE" != preflight ]] || export CUDA_VISIBLE_DEVICES=''
/data/user/mask3dimagewam/.target3d_venv/bin/python \
  scripts/analysis/check_grounding_only_seed44_resume_20260914.py
if [[ "$MODE" == run ]]; then
  exec bash scripts/flux2/run_eval_libero_grounding_only_seeds42_43_44_8gpu.sh run 44 plus --resume
fi
exec bash scripts/flux2/run_eval_libero_grounding_only_seeds42_43_44_8gpu.sh preflight 44 plus
