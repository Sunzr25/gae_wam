#!/usr/bin/env bash
set -euo pipefail
umask 022
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
JOB="${1:?Use imagewam_a|imagewam_b|effectwam_a|effectwam_b}"
MODE="${2:-eval}"
case "$JOB" in imagewam_a|imagewam_b|effectwam_a|effectwam_b) ;; *) exit 2 ;; esac
case "$MODE" in preflight|eval) ;; *) echo 'Use preflight or eval' >&2; exit 2 ;; esac
[[ $# -le 2 ]] || { echo 'Unexpected extra arguments' >&2; exit 2; }
PYTHON=/data/user/mask3dimagewam/.target3d_venv/bin/python
ROOT=/data/user/mask3dimagewam/runs/robotwin-seed43-last30-4x8h100-20260918-r1
PACKET="$ROOT/$JOB/evaluation"
TOOL="$REPO/scripts/analysis/prepare_robotwin_seed43_last30_4x8h100_20260918.py"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$REPO:$REPO/src"
if [[ "$MODE" == preflight ]]; then
  CUDA_VISIBLE_DEVICES='' "$PYTHON" "$TOOL" preflight --root "$ROOT" --job "$JOB"
  exit 0
fi

CUDA_VISIBLE_DEVICES='' "$PYTHON" "$TOOL" check-launch --root "$ROOT" --job "$JOB"
[[ -w "$PACKET" ]] || { echo "Output not writable: $PACKET" >&2; exit 2; }
ATTEMPT="$(mktemp -d "$PACKET/startup-XXXXXXXX")"
chmod 755 "$ATTEMPT"
CACHE="$(mktemp -d /tmp/robotwin-seed43-last30-XXXXXXXX)"
source "$REPO/scripts/flux2/robotwin_h_dev_runtime_20260917.sh"
export PYTHONPATH="$PACKET/code/third_party/RoboTwin/envs/curobo/src:$REPO:$REPO/src"
export TORCH_EXTENSIONS_DIR="$CACHE/torch" TRITON_CACHE_DIR="$CACHE/triton" NUMBA_CACHE_DIR="$CACHE/numba"
export IMAGEWAM_WARP_CACHE_ROOT="$CACHE/warp" WARP_CACHE_PATH="$CACHE/warp"
"$PYTHON" "$REPO/scripts/setup/check_robotwin_h_dev_curobo_20260917.py" \
  --robotwin-root "$PACKET/code/third_party/RoboTwin" --output "$ATTEMPT/curobo_preflight.json"
"$PYTHON" "$TOOL" run --root "$ROOT" --job "$JOB"
echo "[done] $JOB: random 15 tasks / 1500 episodes; $PACKET/summary_random_shard"
