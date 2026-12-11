#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

RUN_DIR="${RUN_DIR:-/data/user/gae_wam/ImageWAM/runs/target3d/libero/target3d-v5-joint-libero-formal-s42-r1}"
export CKPT_PATH="${CKPT_PATH:-${RUN_DIR}/checkpoints/weights/step_030000.pt}"
export DATASET_STATS_PATH="${DATASET_STATS_PATH:-${RUN_DIR}/dataset_stats.json}"
export TASK="${TASK:-libero_flux2_klein_4b_target3d_v5_joint_imagewam}"
export TASK_FILE="${TASK_FILE:-${REPO_ROOT}/configs/eval/libero_target3d_reliability_hard_tasks.list}"


export NUM_TRIALS="${NUM_TRIALS:-5}"
export TRIAL_START="${TRIAL_START:-13}"
export EXPECTED_TASK_COUNT="${EXPECTED_TASK_COUNT:-8}"
export RELIABILITY_LOW="${RELIABILITY_LOW:-0.25}"
export RELIABILITY_HIGH="${RELIABILITY_HIGH:-0.60}"
export RELIABILITY_FLOOR="${RELIABILITY_FLOOR:-0.0}"

export TRIPLET_ID="${TRIPLET_ID:-target3d-v5-joint-hard-trials13-17-$(date -u +%Y%m%d_%H%M%S)}"
export TRIPLET_FAMILY="${TRIPLET_FAMILY:-target3d_v5_joint_reliability}"
export MIDDLE_TAG="${MIDDLE_TAG:-ungated}"
export ROUTED_TAG="${ROUTED_TAG:-routed-v5}"
export OFF_DISPLAY_LABEL="${OFF_DISPLAY_LABEL:-Target3D off}"
export MIDDLE_DISPLAY_LABEL="${MIDDLE_DISPLAY_LABEL:-V5 Current/Future ungated}"
export ROUTED_DISPLAY_LABEL="${ROUTED_DISPLAY_LABEL:-V5 Current/Future routed}"
export REPORT_TITLE="${REPORT_TITLE:-Target3D-v5 LIBERO held-out mechanism evaluation}"


case "${TRIPLET_ACTION:-all}" in
  ungated) export TRIPLET_ACTION=v2 ;;
  routed|routed-v5|v5|full) export TRIPLET_ACTION=rg ;;
esac

exec bash "${SCRIPT_DIR}/run_eval_target3d_v2_reliability_hard.sh" "$@"
