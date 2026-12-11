#!/usr/bin/env bash

set -euo pipefail
umask 022
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE="${1:-preflight}"
case "$MODE" in
  preflight|smoke|eval) ;;
  *) echo 'Usage: bash run_eval_robotwin_prompt_gated_full50_8gpu_20260915.sh [preflight|smoke|eval]' >&2; exit 2 ;;
esac
PYTHON=/data/user/mask3dimagewam/.target3d_venv/bin/python
RUN_PARENT="${ROBOTWIN_PROMPT_GATE_RUN_ROOT:-/data/user/mask3dimagewam/runs/robotwin-prompt-gated-eval-20260915}"
[[ -x "$PYTHON" ]] || { echo "Python not executable: $PYTHON" >&2; exit 2; }
[[ -d "$RUN_PARENT" && -w "$RUN_PARENT" ]] || { echo "Output parent not writable: $RUN_PARENT" >&2; exit 2; }
WORK="$(mktemp -d "$RUN_PARENT/$MODE-XXXXXXXX")"
chmod 755 "$WORK"
PACKET="$WORK/evaluation"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_DISABLED=true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$REPO:$REPO/src"
GPU_IDS="${ROBOTWIN_PROMPT_GATE_GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
PROFILE=full50
if [[ "$MODE" == smoke ]]; then PROFILE=smoke; fi
echo "[prepare] $MODE; independent prompt-gated experiment; output=$PACKET"
CUDA_VISIBLE_DEVICES='' "$PYTHON" "$REPO/scripts/analysis/robotwin_prompt_gate_eval_20260915.py" prepare \
  --packet "$PACKET" --gpu-ids "$GPU_IDS" --profile "$PROFILE"
if [[ "$MODE" == preflight ]]; then
  echo "[CPU PASS] No model inference, simulator or GPU job started: $PACKET"
  exit 0
fi
echo '[run] Only scheduler-allocated GPUs; one policy resident per worker. Historical results untouched.'
exec "$PYTHON" "$PACKET/code/scripts/analysis/robotwin_prompt_gate_eval_20260915.py" run --packet "$PACKET"
