#!/usr/bin/env bash

set -euo pipefail
umask 022
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE="${1:-preflight}"
case "$MODE" in
  preflight|pilot|eval) ;;
  *) echo 'Usage: bash run_robotwin_replan_pilot_8gpu_20260915.sh [preflight|pilot|eval]' >&2; exit 2 ;;
esac
PYTHON=/data/user/mask3dimagewam/.target3d_venv/bin/python
RUN_PARENT="${ROBOTWIN_REPLAN_RUN_ROOT:-/data/user/mask3dimagewam/runs/robotwin-replan-pilot-20260915}"
[[ -x "$PYTHON" ]] || { echo "Python is not executable: $PYTHON" >&2; exit 2; }
[[ -d "$RUN_PARENT" && -w "$RUN_PARENT" ]] || { echo "Run parent is missing/not writable: $RUN_PARENT" >&2; exit 2; }
WORK="$(mktemp -d "$RUN_PARENT/$MODE-XXXXXXXX")"
chmod 755 "$WORK"
PACKET="$WORK/evaluation"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_DISABLED=true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$REPO:$REPO/src"
echo "[prepare] mode=$MODE output=$PACKET"
CUDA_VISIBLE_DEVICES='' "$PYTHON" "$REPO/scripts/analysis/robotwin_replan_pilot_20260915.py" prepare --packet "$PACKET"
if [[ "$MODE" == preflight ]]; then
  echo "[CPU PASS] No simulator, model inference or GPU job started: $PACKET"
  exit 0
fi
GPU_IDS="${ROBOTWIN_REPLAN_GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
ARGS=(run --packet "$PACKET" --gpu-ids "$GPU_IDS")
if [[ "$MODE" == pilot ]]; then ARGS+=(--pilot-only); fi
echo '[run] Explicitly allocated GPUs only. Four arms; no retries; historical evaluations untouched.'
exec "$PYTHON" "$PACKET/code/scripts/analysis/robotwin_replan_pilot_20260915.py" "${ARGS[@]}"
