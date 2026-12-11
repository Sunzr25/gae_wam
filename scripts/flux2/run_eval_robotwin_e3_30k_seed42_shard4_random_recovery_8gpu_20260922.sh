#!/usr/bin/env bash

set -euo pipefail
umask 022
MODE="${1:-eval}"
case "$MODE" in preflight|eval) ;; *) echo 'Use preflight or eval' >&2; exit 2 ;; esac
[[ $# -le 1 ]] || { echo 'Unexpected extra arguments' >&2; exit 2; }
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON=/data/user/mask3dimagewam/.target3d_venv/bin/python
ROOT=/data/user/mask3dimagewam/runs/robotwin-e3-shard4-random-recovery-20260922-r1
PACKET="$ROOT/evaluation"
TOOL="$REPO/scripts/analysis/prepare_robotwin_e3_shard4_random_recovery_20260922.py"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$REPO:$REPO/src"
CUDA_VISIBLE_DEVICES='' "$PYTHON" "$TOOL" preflight --root "$ROOT"
if [[ "$MODE" == preflight ]]; then
  echo '[preflight] PASS: CPU only; no evaluation started'
  exit 0
fi
"$PYTHON" -c 'import torch; assert torch.cuda.device_count()==8, "Submit to a dedicated eight-GPU allocation"'
ATTEMPT="$(mktemp -d "$PACKET/startup-XXXXXXXX")"
chmod 755 "$ATTEMPT"
CACHE="$(mktemp -d /tmp/robotwin-e3-shard4-random-recovery-XXXXXXXX)"
source "$REPO/scripts/flux2/robotwin_h_dev_runtime_20260917.sh"
export PYTHONPATH="$PACKET/code/third_party/RoboTwin/envs/curobo/src:$REPO:$REPO/src"
export TORCH_EXTENSIONS_DIR="$CACHE/torch" TRITON_CACHE_DIR="$CACHE/triton" NUMBA_CACHE_DIR="$CACHE/numba"
export IMAGEWAM_WARP_CACHE_ROOT="$CACHE/warp" WARP_CACHE_PATH="$CACHE/warp"
"$PYTHON" "$REPO/scripts/setup/check_robotwin_h_dev_curobo_20260917.py" \
  --robotwin-root "$PACKET/code/third_party/RoboTwin" --output "$ATTEMPT/curobo_preflight.json"
"$PYTHON" "$TOOL" run --root "$ROOT"
echo "[done] E3 shard4 random recovered; completed clean retained. $PACKET/summary_shard4_clean_random.json"
