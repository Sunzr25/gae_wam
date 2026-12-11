#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export RUN_ID="${RUN_ID:-target3d-v5-joint-libero-frustum-smoke-s42-r1}"
export MAX_STEPS="${MAX_STEPS:-300}"
export SAVE_EVERY="${SAVE_EVERY:-300}"
export EVAL_EVERY="${EVAL_EVERY:-0}"
export RESUME="null"
export TARGET3D_DEBUG_FINITE="${TARGET3D_DEBUG_FINITE:-1}"

exec bash "${SCRIPT_DIR}/run_target3d_v5_joint_libero.sh" \
  "warmup_steps=${WARMUP_STEPS:-50}" \
  "$@"
