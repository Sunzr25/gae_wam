#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export TASK="${TASK:-robotwin_flux2_klein_4b_target3d_v51_residual_clean_imagewam}"
export RUN_ID="${RUN_ID:-target3d-v51-residual-robotwin-seed${SEED:-42}-r1}"
export MAX_STEPS="${MAX_STEPS:-30000}"
export RESUME="${RESUME:-null}"
export SAVE_EVERY="${SAVE_EVERY:-2000}"
export EVAL_EVERY="${EVAL_EVERY:-0}"
export WANDB_ENABLED="${WANDB_ENABLED:-false}"
export TENSORBOARD_ENABLED="${TENSORBOARD_ENABLED:-false}"
export TARGET3D_EXECUTE="${TARGET3D_EXECUTE:-true}"

exec bash "${SCRIPT_DIR}/run_target3d_j2_robotwin.sh" "$@"
