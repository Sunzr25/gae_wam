#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export CKPT_PATH="${CKPT_PATH:-/data/user/gae_wam/ImageWAM/runs/target3d/libero/target3d-v3-adapt-libero-seed42-r1/checkpoints/weights/step_002000.pt}"
export DATASET_STATS_PATH="${DATASET_STATS_PATH:-/data/user/gae_wam/ImageWAM/runs/target3d/libero/target3d-v2-libero-seed42/dataset_stats.json}"
export TASK="${TASK:-libero_flux2_klein_4b_target3d_v3_adapt_imagewam}"
export TASK_FILE="${TASK_FILE:-${REPO_ROOT}/configs/eval/libero_all_40_tasks.list}"
export NUM_TRIALS="${NUM_TRIALS:-5}"
export TRIAL_START="${TRIAL_START:-13}"
export PAIR_ID="${PAIR_ID:-target3d-v3-full-trials13-17-$(date -u +%Y%m%d_%H%M%S)}"
export PAIR_ROOT="${PAIR_ROOT:-${REPO_ROOT}/evaluate_results/target3d_v3_paired}"
export METHOD_DISPLAY_LABEL="${METHOD_DISPLAY_LABEL:-Target3D-v3}"
export REPORT_TITLE="${REPORT_TITLE:-Target3D-v3 full 40-task paired LIBERO evaluation}"

exec bash "${SCRIPT_DIR}/run_eval_target3d_v2_libero_paired.sh" "$@"
