#!/usr/bin/env bash

set -euo pipefail
umask 022
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TRIAL="${1:?Use e0, e1 or i1}"
MODE="${2:-preflight}"
case "$TRIAL" in
  e0) NAME=e0_reference ;;
  e1) NAME=e1_balanced ;;
  i1) NAME=i1_matched ;;
  *) echo 'Use e0, e1 or i1' >&2; exit 2 ;;
esac
case "$MODE" in preflight|eval) ;; *) echo 'Use preflight or eval' >&2; exit 2 ;; esac
PYTHON=/data/user/mask3dimagewam/.target3d_venv/bin/python
FLUX=/data/user/gae_wam/ImageWAM/third_party/flux2
PARENT=/data/user/mask3dimagewam/runs/robotwin-h-dev-eval-20260917
RUN="/data/user/mask3dimagewam/runs/robotwin-h-tuning-clean-20260917/${NAME}-seed42-sched30000-stop6000-r1"
[[ -d "$PARENT" && -w "$PARENT" && -x "$PARENT" ]] || { echo "Output parent not writable: $PARENT" >&2; exit 2; }
WORK="$(mktemp -d "$PARENT/${TRIAL}-${MODE}-XXXXXXXX")"
chmod 755 "$WORK"
PACKET="$WORK/evaluation"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$REPO:$REPO/src:$FLUX/src:$FLUX"
ARGS=()
if [[ "$MODE" == preflight ]]; then ARGS+=(--allow-pending); fi
echo "[HPO-dev] trial=$TRIAL mode=$MODE checkpoint=step_006000.pt output=$PACKET"
CUDA_VISIBLE_DEVICES='' "$PYTHON" "$REPO/scripts/analysis/prepare_robotwin_h_tuning_eval_20260917.py" \
  --run "$RUN" --output "$PACKET" --episodes 10 \
  --clean-seeds "$PARENT/shared-seeds-v1/clean.json" \
  --random-seeds "$PARENT/shared-seeds-v1/random.json" "${ARGS[@]}"
if [[ "$MODE" == preflight ]]; then
  echo "[preflight] CPU only; check ready/blockers in $PACKET/manifest.json"
  exit 0
fi
CACHE="$(mktemp -d /tmp/robotwin-h-dev-eval-XXXXXXXX)"
source "$REPO/scripts/flux2/robotwin_h_dev_runtime_20260917.sh"
CUROBO="$PACKET/code/third_party/RoboTwin/envs/curobo"
export PYTHONPATH="$CUROBO/src:$PYTHONPATH"
export WARP_CACHE_PATH="$CACHE/planner/warp" IMAGEWAM_WARP_CACHE_ROOT="$CACHE/planner/warp"
export TORCH_EXTENSIONS_DIR="$CACHE/planner/torch" NUMBA_CACHE_DIR="$CACHE/planner/numba"
"$PYTHON" "$REPO/scripts/setup/check_robotwin_h_dev_curobo_20260917.py" \
  --robotwin-root "$PACKET/code/third_party/RoboTwin" --output "$WORK/curobo_preflight.json"
"$PYTHON" "$REPO/scripts/analysis/robotwin_parallel_eval_queue_20260917.py" run \
  --packet "$PACKET" --output "$WORK/queue" --gpu-ids "$CUDA_VISIBLE_DEVICES" --workers-per-gpu 1
"$PYTHON" "$REPO/scripts/analysis/summarize_robotwin_h_dev_eval_20260917.py" --packet "$PACKET" --queue "$WORK/queue"
echo "[done] $TRIAL clean500 + random500: $PACKET/summary"
