#!/usr/bin/env bash

set -euo pipefail
umask 022
TASK_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE="${1:-plan}"
EVAL_SEED="${2:-all}"
BENCHMARK="${3:-both}"
case "$MODE" in plan|preflight|run) ;; *) echo 'Usage: launcher plan|preflight|run [42|43|44|all] [standard|plus|both] [Python options]' >&2; exit 2 ;; esac
shift "$(( $# < 3 ? $# : 3 ))"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$TASK_REPO:$TASK_REPO/src"
[[ "$MODE" == run ]] || export CUDA_VISIBLE_DEVICES=''
cd "$TASK_REPO"
exec /data/user/mask3dimagewam/.target3d_venv/bin/python \
  scripts/analysis/grounding_only_eval_seeds42_43_44_20260907.py \
  --mode "$MODE" --seed "$EVAL_SEED" --benchmark "$BENCHMARK" "$@"
