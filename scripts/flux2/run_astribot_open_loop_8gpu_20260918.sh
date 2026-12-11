#!/usr/bin/env bash
set -euo pipefail
umask 022
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PHASE="${1:-pilot}"
case "$PHASE" in pilot|full) ;; *) echo 'Use pilot or full' >&2; exit 2 ;; esac
PYTHON=/data/user/mask3dimagewam/.target3d_venv/bin/python
OUTPUT="$REPO/artifacts/astribot_open_loop/20260918_r2"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_DISABLED=true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$REPO"
CACHE="$(mktemp -d /tmp/astribot-open-loop-XXXXXXXX)"
export XDG_CACHE_HOME="$CACHE/xdg" MPLCONFIGDIR="$CACHE/mpl"
export TORCH_EXTENSIONS_DIR="$CACHE/torch" TRITON_CACHE_DIR="$CACHE/triton"
export NUMBA_CACHE_DIR="$CACHE/numba"
"$PYTHON" -c 'import torch; assert torch.cuda.device_count()==8, "Requires the assigned eight-GPU allocation"'
echo "[astribot-open-loop] phase=$PHASE output=$OUTPUT no robot / no training"
exec "$PYTHON" "$REPO/scripts/analysis/astribot_open_loop_20260918.py" launch --output "$OUTPUT" --phase "$PHASE"
