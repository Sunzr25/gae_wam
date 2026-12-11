#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R4_ROOT="/data/user/gae_wam/ImageWAM/runs/target3d/libero/j1-libero-v23-seed42-r4"

export RUN_ID="${RUN_ID:-j1-libero-v23-seed42-r5-joint}"
export RESUME="${RESUME:-${R4_ROOT}/checkpoints/weights/step_030000.pt}"
export MAX_STEPS="${MAX_STEPS:-5000}"
export SAVE_EVERY="${SAVE_EVERY:-1000}"
export EVAL_EVERY="${EVAL_EVERY:-0}"
export WANDB_ENABLED="${WANDB_ENABLED:-false}"
export TENSORBOARD_ENABLED="${TENSORBOARD_ENABLED:-false}"

exec bash "${SCRIPT_DIR}/run_target3d_j1_libero_v23.sh" \
  "task=libero_flux2_klein_4b_target3d_joint_imagewam" \
  "$@"
