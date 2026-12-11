#!/usr/bin/env bash
set -euo pipefail
umask 022
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SHARD="${1:?Use shard1|shard2|shard3|shard4}"
MODE="${2:-eval}"
case "$SHARD" in shard1|shard2|shard3|shard4) ;; *) exit 2 ;; esac
case "$MODE" in preflight|eval) ;; *) echo 'Use preflight or eval' >&2; exit 2 ;; esac
[[ $# -le 2 ]] || { echo 'Unexpected extra arguments' >&2; exit 2; }
PYTHON=/data/user/mask3dimagewam/.target3d_venv/bin/python
ROOT=/data/user/mask3dimagewam/runs/robotwin-h-dev-eval-20260917/e3-dev10-4shards-20260919-r1
WORK="$ROOT/$SHARD"
PACKET="$ROOT/evaluation"
TOOL="$REPO/scripts/analysis/prepare_robotwin_h_e3_dev10_4shards_20260919.py"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$REPO:$REPO/src"
CUDA_VISIBLE_DEVICES='' "$PYTHON" "$TOOL" preflight --root "$ROOT" --shard "$SHARD"
if [[ "$MODE" == preflight ]]; then exit 0; fi
ATTEMPT="$(mktemp -d "$WORK/startup-XXXXXXXX")"
chmod 755 "$ATTEMPT"
CACHE="$(mktemp -d /tmp/robotwin-e3-dev10-XXXXXXXX)"
source "$REPO/scripts/flux2/robotwin_h_dev_runtime_20260917.sh"
export PYTHONPATH="$PACKET/code/third_party/RoboTwin/envs/curobo/src:$REPO:$REPO/src"
export TORCH_EXTENSIONS_DIR="$CACHE/torch" TRITON_CACHE_DIR="$CACHE/triton" NUMBA_CACHE_DIR="$CACHE/numba"
export IMAGEWAM_WARP_CACHE_ROOT="$CACHE/warp" WARP_CACHE_PATH="$CACHE/warp"
"$PYTHON" "$REPO/scripts/setup/check_robotwin_h_dev_curobo_20260917.py" \
  --robotwin-root "$PACKET/code/third_party/RoboTwin" --output "$ATTEMPT/curobo_preflight.json"
"$PYTHON" "$TOOL" run --root "$ROOT" --shard "$SHARD" --gpu-ids "$CUDA_VISIBLE_DEVICES"
echo "[accounted] E3 fixed-10 $SHARD: $WORK/summary.json; check technical-missing coverage"
