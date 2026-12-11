#!/usr/bin/env bash
set -euo pipefail
umask 022
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
METHOD="${1:?Use e3|i1}"
JOB="${2:?Use shard1|shard2|shard3|shard4}"
MODE="${3:-eval}"
case "$METHOD" in e3|i1) ;; *) echo 'Use e3 or i1' >&2; exit 2 ;; esac
case "$JOB" in shard1|shard2|shard3|shard4) ;; *) echo 'Use shard1..shard4' >&2; exit 2 ;; esac
case "$MODE" in preflight|eval) ;; *) echo 'Use preflight or eval' >&2; exit 2 ;; esac
[[ $# -le 3 ]] || { echo 'Unexpected extra arguments' >&2; exit 2; }
PYTHON=/data/user/mask3dimagewam/.target3d_venv/bin/python
ROOT="/data/user/mask3dimagewam/runs/robotwin-${METHOD}-full30k-eval-seed42-4x8gpu-20260921-r1"
PACKET="$ROOT/$JOB/evaluation"
TOOL="$REPO/scripts/analysis/prepare_robotwin_e3_i1_full30k_seed42_4shards_20260921.py"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$REPO:$REPO/src"
if [[ "$MODE" == preflight ]]; then
  CUDA_VISIBLE_DEVICES='' "$PYTHON" "$TOOL" preflight --method "$METHOD" --root "$ROOT" --job "$JOB"
  exit 0
fi

CUDA_VISIBLE_DEVICES='' "$PYTHON" "$TOOL" check-launch --method "$METHOD" --root "$ROOT" --job "$JOB"
ATTEMPT="$(mktemp -d "$PACKET/startup-XXXXXXXX")"
chmod 755 "$ATTEMPT"
CACHE="$(mktemp -d "/tmp/robotwin-${METHOD}-full30k-seed42-XXXXXXXX")"
source "$REPO/scripts/flux2/robotwin_h_dev_runtime_20260917.sh"
export PYTHONPATH="$PACKET/code/third_party/RoboTwin/envs/curobo/src:$REPO:$REPO/src"
export TORCH_EXTENSIONS_DIR="$CACHE/torch" TRITON_CACHE_DIR="$CACHE/triton" NUMBA_CACHE_DIR="$CACHE/numba"
export IMAGEWAM_WARP_CACHE_ROOT="$CACHE/warp" WARP_CACHE_PATH="$CACHE/warp"
"$PYTHON" "$REPO/scripts/setup/check_robotwin_h_dev_curobo_20260917.py" \
  --robotwin-root "$PACKET/code/third_party/RoboTwin" --output "$ATTEMPT/curobo_preflight.json"
"$PYTHON" "$TOOL" run --method "$METHOD" --root "$ROOT" --job "$JOB"
echo "[done] $METHOD $JOB: clean + random; $PACKET/summary_{clean,random}_shard.json"
