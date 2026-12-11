#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"


export RUN_ID="${RUN_ID:-target3d-v3-adapt-libero-seed${SEED:-42}-r1}"
export RESUME="${RESUME:-/data/user/gae_wam/ImageWAM/runs/target3d/libero/target3d-v2-libero-seed42/checkpoints/weights/step_008000.pt}"
export MAX_STEPS="${MAX_STEPS:-2000}"
export SAVE_EVERY="${SAVE_EVERY:-500}"
export EVAL_EVERY="${EVAL_EVERY:-0}"
export WANDB_ENABLED="${WANDB_ENABLED:-false}"
export TENSORBOARD_ENABLED="${TENSORBOARD_ENABLED:-false}"

exec bash "${SCRIPT_DIR}/run_target3d_j1_libero_v23.sh" \
  task=libero_flux2_klein_4b_target3d_v3_adapt_imagewam \
  "$@"
