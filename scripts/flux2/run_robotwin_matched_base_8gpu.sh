#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export USE_CLEAN_ROBOTWIN=true
export TASK_NAME_OVERRIDE=robotwin_flux2_klein_4b_matched_clean_imagewam
export RUN_ID="${RUN_ID:-robotwin-matched-clean-seed${SEED:-42}}"
export WANDB_ENABLED="${WANDB_ENABLED:-false}"
export TENSORBOARD_ENABLED="${TENSORBOARD_ENABLED:-false}"

exec bash "${SCRIPT_DIR}/run_train_flux2_robotwin_8gpu.sh" \
  max_steps="${MAX_STEPS:-30000}" \
  seed="${SEED:-42}" \
  save_every="${SAVE_EVERY:-2000}" \
  eval_every="${EVAL_EVERY:-0}" \
  output_dir="${OUTPUT_DIR:-/data/user/gae_wam/ImageWAM/runs/target3d/robotwin/${RUN_ID}}" \
  "$@"
