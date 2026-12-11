#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

: "${CKPT_PATH:?Set CKPT_PATH to a V5 joint Target3D weights checkpoint.}"
: "${DATASET_STATS_PATH:?Set DATASET_STATS_PATH to the matching dataset_stats.json.}"
export TASK="${TASK:-robotwin_flux2_klein_4b_target3d_v5_joint_imagewam}"

exec bash "${SCRIPT_DIR}/run_eval_target3d_robotwin.sh" "$@"

