#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export TASK=robotwin_flux2_klein_4b_matched_imagewam
export USE_CLEAN_ROBOTWIN=true
export ROBOTWIN_CAMERA_LAYOUT=compact_288x256
export PHASES="${PHASES:-[clean,random]}"
export EVAL_NUM_EPISODES="${EVAL_NUM_EPISODES:-100}"
export ACTION_HORIZON="${ACTION_HORIZON:-16}"
export REPLAN_STEPS="${REPLAN_STEPS:-16}"

extra=(
  "EVALUATION.target3d_runtime.camera_drop_count=${CAMERA_DROP_COUNT:-0}"
)
if [ -n "${TASK_NAMES:-}" ]; then
  extra+=("EVALUATION.task_name=${TASK_NAMES}")
fi

exec bash "${SCRIPT_DIR}/run_eval_flux2_robotwin.sh" "${extra[@]}" "$@"
