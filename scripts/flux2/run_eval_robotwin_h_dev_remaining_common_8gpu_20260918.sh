#!/usr/bin/env bash

set -euo pipefail
umask 022
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TRIAL="${1:?Use e0, e1 or i1}"
MODE="${2:-eval}"
case "$TRIAL" in e0|e1|i1) ;; *) echo 'Use e0, e1 or i1' >&2; exit 2 ;; esac
case "$MODE" in preflight|eval) ;; *) echo 'Use preflight or eval' >&2; exit 2 ;; esac
PYTHON=/data/user/mask3dimagewam/.target3d_venv/bin/python
FLUX=/data/user/gae_wam/ImageWAM/third_party/flux2
WORK="/data/user/mask3dimagewam/runs/robotwin-h-dev-eval-20260917/${TRIAL}-remaining-20260918-r1"
PACKET="$WORK/evaluation"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$REPO:$REPO/src:$FLUX/src:$FLUX"
CUDA_VISIBLE_DEVICES='' "$PYTHON" "$REPO/scripts/analysis/resume_robotwin_h_dev_eval_20260918.py" check --work "$WORK"
if [[ "$MODE" == preflight ]]; then
  echo "[preflight] CPU only; retained results verified; no GPU work started: $WORK"
  exit 0
fi
[[ -w "$WORK" && -w "$PACKET" ]] || { echo "Recovery output not writable: $WORK" >&2; exit 2; }
ATTEMPT="$(mktemp -d "$WORK/startup-XXXXXXXX")"
chmod 755 "$ATTEMPT"
CACHE="$(mktemp -d /tmp/robotwin-h-dev-remaining-XXXXXXXX)"
source "$REPO/scripts/flux2/robotwin_h_dev_runtime_20260917.sh"
CUROBO="$PACKET/code/third_party/RoboTwin/envs/curobo"
export PYTHONPATH="$CUROBO/src:$PYTHONPATH"
export WARP_CACHE_PATH="$CACHE/planner/warp" IMAGEWAM_WARP_CACHE_ROOT="$CACHE/planner/warp"
export TORCH_EXTENSIONS_DIR="$CACHE/planner/torch" NUMBA_CACHE_DIR="$CACHE/planner/numba"
"$PYTHON" "$REPO/scripts/setup/check_robotwin_h_dev_curobo_20260917.py" \
  --robotwin-root "$PACKET/code/third_party/RoboTwin" --output "$ATTEMPT/curobo_preflight.json"
"$PYTHON" "$REPO/scripts/analysis/resume_robotwin_h_dev_eval_20260918.py" run \
  --work "$WORK" --gpu-ids "$CUDA_VISIBLE_DEVICES"
"$PYTHON" "$REPO/scripts/analysis/summarize_robotwin_h_dev_eval_20260917.py" --packet "$PACKET" --queue "$WORK/queue"
echo "[done] $TRIAL retained + remaining = clean500 + random500: $PACKET/summary"
